"""FastLLM 正式入口的进程 TP 适配层；权重、采样和前向仍由 C++/CUDA 执行。"""

from datetime import datetime, timezone
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import sys
import threading
import uuid

from .qwen3_process_chat import prepare_request, validate_request
from .qwen3_process_session import BACKEND, GenerationCancelled, Qwen3ProcessSession


def process_devices(spec):
    """解析可见设备的逻辑编号；裸数字为卡数，不裁剪、不套用线程后端的比例分片。"""
    spec = str(spec or '').strip()
    if spec == 'auto':
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible is None:
            raise ValueError('--tp auto requires CUDA_VISIBLE_DEVICES; alternatively use --tp 2 or --tp 0,1')
        entries = visible.split(',')
        if not entries or any(not item.strip() or item.strip() == '-1' for item in entries):
            raise ValueError('CUDA_VISIBLE_DEVICES has no usable devices')
        ids = list(range(len(entries)))
    elif re.fullmatch(r'[0-9]+', spec):
        count = int(spec)
        if count > 64:
            raise ValueError('process TP supports at most 64 ranks')
        ids = list(range(count)) if count else [0]
    elif re.fullmatch(r'[0-9]+(?:,[0-9]+)+', spec):
        ids = list(map(int, spec.split(',')))
    else:
        raise ValueError('process TP requires --tp N, --tp 0,1 or --tp auto; weighted/device specs are unsupported')
    if not 1 <= len(ids) <= 64 or len(set(ids)) != len(ids) or any(i > 2147483647 for i in ids):
        raise ValueError('TP devices must be distinct nonnegative logical indices, at most 64 ranks')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None and (not visible.strip() or any(i >= len(visible.split(',')) for i in ids) or
                                any(x.strip() in ('', '-1') for x in visible.split(','))):
        raise ValueError('--tp exceeds CUDA_VISIBLE_DEVICES; use logical indices, not physical GPU IDs')
    return ','.join(map(str, ids))


def native_binary(value, name):
    """只使用显式指定、包内或 PATH 中的已有产物，不触发编译或下载。"""
    if value:
        path = Path(value).expanduser().resolve()
    else:
        bundled = Path(__file__).resolve().parent / name
        found = str(bundled) if bundled.is_file() else shutil.which(name)
        if not found:
            raise ValueError(f'{name} not found; build BUILD_PROCESS_TP=ON with USE_CUDA=ON on the server, '
                             'then set --tp-binary/--tp-worker')
        path = Path(found).resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f'native executable is missing or not executable: {path}')
    return path


def validate_options(args, *, allow_dp=False, allow_pd=False):
    """进程后端仅接受已实现的参数；拒绝线程后端专用配置，绝不静默忽略。"""
    from .util import make_normal_parser, add_server_args
    from .parallel_config import prepare_parallel_entry, is_attention_ep

    from .weight_offload import OPTIONS, configuration
    offload = configuration(args)
    if offload and getattr(args, "cuda_graph", False):
        raise ValueError("CPU weight offload requires Eager execution")
    prepare_parallel_entry(args)
    if getattr(args, 'dp', 1) > 1 and not allow_dp:
        raise ValueError('DP>1 requires the model factory or ProcessDPModel, not ProcessTPModel')

    parser = make_normal_parser('process validation')
    add_server_args(parser)
    from .pd.cli import add_service_args
    add_service_args(parser)
    defaults = vars(parser.parse_args([]))
    allowed = {'model', 'path', 'dp', 'attention_dp', 'ep', 'moe_parallel_mode', 'dp_routing', 'tp', 'tp_backend', 'tp_binary', 'tp_worker', 'tp_output', 'tp_timeout',
               'tp_request_timeout', 'tp_queue_size', 'tp_request_log', 'host', 'port', 'model_name', 'cuda_graph', 'custom_allreduce', 'tokens', 'page_size', 'batch_invariant'}
    allowed.update(OPTIONS)
    if offload:
        allowed.add('threads')
    if offload.get('mode') == 'paged':
        allowed.update({'max_context_length', 'cache_dir'})
    if allow_pd:
        allowed.update({'role', 'router_managed', 'instance', 'pd_token', 'pd_growth_budget', 'pd_long_threshold',
                        'pd_model_id', 'pd_return_kv', 'pd_retention'})
    compatible = {'dtype': ('auto', 'float16'), 'atype': ('auto', 'float16'),
                  'kv_cache_dtype': ('auto', 'float16'), 'kv_cache_layout': ('auto', 'continuous') if is_attention_ep(args) else ('auto', 'paged'),
                  'device': (None, ''), 'FASTLLM_ACTIVATE_NUMA': ('OFF',), 'FASTLLM_NUMA_THREADS': (27,),
                  'max_batch': (-1, 1), 'enable_thinking': ('', 'false'),
                  'prefix_cache': ('', 'false', 'true'), 'cache_history': ('', 'false'), 'cache_fast': ('', 'false')}
    frontend = {'command', 'version', 'prompt', 'max_new_tokens', '_model_config_loaded', '_explicit_tp_backend'}
    for key, value in vars(args).items():
        if key in allowed or key in frontend:
            continue
        if key in compatible:
            valid = value in compatible[key]
        else:
            valid = key in defaults and value == defaults[key]
        if not valid:
            if key == 'kv_cache_layout' and not is_attention_ep(args):
                raise ValueError('Qwen3 process TP does not support continuous KV; use --kv-cache-layout paged or auto')
            raise ValueError(f'process TP does not support {key}={value!r}; no thread fallback')
    for key in ('FASTLLM_PREFIX_CACHE', 'FASTLLM_CUDA_GRAPH', 'FASTLLM_CUDA_CUSTOM_ALLREDUCE',
                'FASTLLM_CUDA_TP2_P2P_ALLREDUCE'):
        if os.environ.get(key, '').strip().lower() not in ('', '0', 'false', 'off'):
            if key == 'FASTLLM_PREFIX_CACHE':
                raise ValueError('process TP rejects FASTLLM_PREFIX_CACHE; use --prefix-cache true')
            if key == 'FASTLLM_CUDA_GRAPH':
                raise ValueError('process TP rejects FASTLLM_CUDA_GRAPH; use --cuda-graph for Decode Graph')
            if key == 'FASTLLM_CUDA_CUSTOM_ALLREDUCE':
                raise ValueError('process TP rejects FASTLLM_CUDA_CUSTOM_ALLREDUCE; use --custom-allreduce')
            raise ValueError(f'process TP does not support {key} yet')
    if is_attention_ep(args) and (getattr(args, 'page_size', -1) != -1 or
                                  (offload.get('mode') != 'paged' and getattr(args, 'tokens', -1) != -1)):
        raise ValueError('MoE does not support dense paged cache configuration')
    for name in ('page_size', 'tokens'):
        value = getattr(args, name, -1)
        if type(value) is not int or (value != -1 and not 1 <= value <= 2147483647):
            raise ValueError(f'{name} must be -1 or a positive int32')
    if type(getattr(args, 'custom_allreduce', False)) is not bool:
        raise ValueError('custom_allreduce must be boolean')
    if type(getattr(args, 'cuda_graph', False)) is not bool:
        raise ValueError('cuda_graph must be boolean')
    if type(getattr(args, 'batch_invariant', False)) is not bool:
        raise ValueError('batch_invariant must be boolean')
    if getattr(args, 'batch_invariant', False) and not is_attention_ep(args):
        raise ValueError('batch-invariant currently requires Attention DP/EP')
    if not sys.platform.startswith('linux'):
        raise ValueError('process TP currently requires Linux + NVIDIA CUDA')
    if hasattr(args, 'max_new_tokens') and (type(args.max_new_tokens) is not int or not 1 <= args.max_new_tokens <= 2048):
        raise ValueError('max-new-tokens must be in 1..2048')
    if getattr(args, 'prompt', None) is not None and (not isinstance(args.prompt, str) or not args.prompt.strip()):
        raise ValueError('prompt must be nonempty text')
    timeout = getattr(args, 'tp_timeout', 180)
    request_timeout = getattr(args, 'tp_request_timeout', 120)
    size = getattr(args, 'tp_queue_size', 8)
    if (type(timeout) not in (int, float) or type(request_timeout) not in (int, float) or
            not math.isfinite(timeout) or not math.isfinite(request_timeout) or
            not 0 < request_timeout <= timeout or type(size) is not int or size < 1):
        raise ValueError('require 0 < tp-request-timeout <= tp-timeout and positive tp-queue-size')
    if getattr(args, 'command', None) in ('serve', 'server'):
        port = getattr(args, 'port', 8080)
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError('port must be in 0..65535')


class ProcessTPModel:
    """模型工厂的进程后端：常驻权重、串行请求、可选前缀快照；提供显式清理与上下文管理。"""

    tp_backend = 'process'
    backend = BACKEND

    def __init__(self, args, *, _device_ids=None, _environment=None, _defer_startup=False):
        from .util import load_model_args
        from .parallel_config import is_attention_ep

        load_model_args(args)
        validate_options(args)
        moe = self.backend == 'qwen_moe_attention_dp_ep'
        if is_attention_ep(args) != moe:
            raise ValueError('Attention DP/EP requires ProcessMoeModel through the model factory')
        if _defer_startup and moe:
            raise ValueError('deferred startup is only supported for ordinary DP replicas')
        self.devices = process_devices(getattr(args, 'tp', '') or ('1' if _device_ids is not None else ''))
        if _device_ids is not None:
            # DP 内部分配传递逻辑编号，不能重新按裸数字卡数解析单卡编号 1。
            if (not isinstance(_device_ids, (list, tuple)) or not 1 <= len(_device_ids) <= 64 or
                    any(type(i) is not int or not 0 <= i <= 2147483647 for i in _device_ids) or
                    len(set(_device_ids)) != len(_device_ids)):
                raise ValueError('invalid allocated replica devices')
            self.devices = ','.join(map(str, _device_ids))
        self.model_path = Path(getattr(args, 'path', '') or args.model or '').expanduser().resolve()
        if not self.model_path.is_dir() or not (self.model_path / 'config.json').is_file():
            raise ValueError('process TP requires a local HF Qwen3 model directory; no automatic download')
        self.config = json.loads((self.model_path / 'config.json').read_text())
        expected_types = ('qwen2_moe',) if moe else ('qwen3', 'qwen2_moe')
        if self.config.get('model_type') not in expected_types or self.config.get('quantization_config'):
            raise ValueError('process backend requires unquantized Qwen2 MoE' if moe else
                             'process TP requires unquantized Qwen3 or Qwen2 MoE')
        binary = native_binary(getattr(args, 'tp_binary', ''), 'fastllm_moe_generate' if moe else 'fastllm_tp_generate')
        worker = native_binary(getattr(args, 'tp_worker', ''), 'fastllm_tp_worker')
        os.environ.setdefault('USE_TORCH', '0')
        from transformers import AutoTokenizer
        self.hf_tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), local_files_only=True,
                                                        trust_remote_code=False)
        self.output = Path(getattr(args, 'tp_output', 'process-tp-results')).resolve() / (
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8])
        self.output.mkdir(parents=True)
        self._text_lock = threading.Lock()
        self._stream_lock = self._text_lock
        self._lifecycle_lock = threading.Lock()
        self._pending_cancels = []
        self._closing = False
        session_class = Qwen3ProcessSession
        session_options = dict(custom_allreduce=getattr(args, 'custom_allreduce', False))
        session_options.update(page_size=getattr(args, 'page_size', -1), cache_tokens=getattr(args, 'tokens', -1))
        if moe:
            from contextlib import nullcontext
            from .qwen_moe_process_session import QwenMoeProcessSession
            session_class = QwenMoeProcessSession
            session_options = dict(routing=getattr(args, 'dp_routing', None) or 'load',
                                   queue_size=getattr(args, 'tp_queue_size', 8),
                                   batch_invariant=getattr(args, 'batch_invariant', False))
            self._stream_lock = nullcontext()
        from .weight_offload import worker_environment
        self.session = session_class(binary, worker, self.model_path, self.devices,
                                          self.output / 'session', timeout=getattr(args, 'tp_timeout', 180),
                                          cuda_graph=getattr(args, 'cuda_graph', False),
                                          prefix_cache=getattr(args, 'prefix_cache', '') == 'true',
                                          request_log=getattr(args, 'tp_request_log', 'on') == 'on',
                                          environment=worker_environment(args, _environment), **session_options)
        # 普通 DP 先登记副本的资源所有权，再显式启动和等待；单副本仍同步加载。
        if not _defer_startup:
            self.session.__enter__()
        args.path = str(self.model_path)

    @property
    def state(self):
        return self.session.state

    @property
    def ready(self):
        return self.session.ready

    @property
    def timeout(self):
        return self.session.timeout

    def generate(self, request, *, cancel_event=None, on_token=None):
        """提交已编码请求；采样和循环留在 C++，on_token 不得重入生成或关闭模型。"""
        validate_request(request, self.config['vocab_size'])
        cancel_event = cancel_event if cancel_event is not None else threading.Event()
        with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError('process TP model is closed')
            self._pending_cancels.append(cancel_event)
        try:
            return self.session.generate(request, cancel_event=cancel_event, on_token=on_token)
        finally:
            with self._lifecycle_lock:
                self._pending_cancels.remove(cancel_event)

    def _request(self, query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed):
        if repeat_penalty != 1.0:
            raise ValueError('process TP currently requires repeat_penalty=1.0')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be nonempty text')
        messages = []
        for pair in history or []:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(not isinstance(x, str) for x in pair):
                raise ValueError('history must contain (user text, assistant text) pairs')
            messages.extend([dict(role='user', content=pair[0]), dict(role='assistant', content=pair[1])])
        messages.append(dict(role='user', content=query))
        return prepare_request(self.model_path, self.hf_tokenizer, None, messages=messages,
                               max_new_tokens=max_length, top_k=top_k, top_p=top_p, temperature=temperature, seed=seed)

    def response(self, query, history=None, max_length=32, top_k=0, top_p=1.0,
                 temperature=0.0, repeat_penalty=1.0, seed=0):
        with self._text_lock:
            request = self._request(query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed)
            report = self.generate(request)
            return self.hf_tokenizer.decode(report['token_ids'], skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)

    def stream_response(self, query, history=None, max_length=32, top_k=0, top_p=1.0,
                        temperature=0.0, repeat_penalty=1.0, seed=0):
        """/** 将文本转换为请求，复用有界流的取消、排空和KV清理语义。 */"""
        with self._text_lock:
            request = self._request(query, history, max_length, top_k, top_p, temperature, repeat_penalty, seed)
        yield from self._stream_request(request)

    def _stream_request(self, request):
        """/** 执行已分词的正式请求；DP在分发前准备相同Token，提前关闭流仍取消并等待回收。 */"""
        from .qwen3_process_server import IncrementalTextDecoder

        with self._stream_lock:
            events, cancel, done, errors = queue.Queue(maxsize=64), threading.Event(), threading.Event(), []
            decoder = IncrementalTextDecoder(self.hf_tokenizer)

            def emit(text):
                if not text or cancel.is_set():
                    return
                try:
                    events.put_nowait(text)
                except queue.Full:
                    raise RuntimeError('text stream consumer too slow')

            def run():
                try:
                    self.generate(request, cancel_event=cancel, on_token=lambda token: emit(decoder.push(token)))
                    emit(decoder.finish())
                except BaseException as error:
                    errors.append(error)
                finally:
                    done.set()

            thread = threading.Thread(target=run, name='process-tp-text')
            thread.start()
            try:
                while not done.is_set() or not events.empty():
                    try:
                        text = events.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    yield text
                if errors:
                    raise errors[0]
            finally:
                cancel.set()
                thread.join(self.timeout + 40)
                if thread.is_alive():
                    raise RuntimeError('text stream did not stop within session timeout')
                # 不能将取消时的协议/回收失败吞掉；正常协作取消允许复用模型。
                if errors and not isinstance(errors[0], GenerationCancelled) and self.state != 'ready':
                    raise errors[0]

    def clear_prefix_cache(self):
        """清空跨请求前缀快照；等待当前生成完成，不卸载权重。"""
        with self._lifecycle_lock:
            if self._closing:
                raise RuntimeError('process TP model is closed')
        return self.session.clear_prefix_cache()

    def release_memory(self):
        with self._lifecycle_lock:
            self._closing = True
            for cancel in self._pending_cancels:
                cancel.set()
        self.session.close()

    close = release_memory

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


@contextmanager
def process_termination_scope():
    """/** CLI 主线程在模型加载/执行期间将 SIGTERM 转为异常，保证上下文回收副本。 */"""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def terminate(signum, _):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def run_chat(args):
    """正式 chat/run 命令；沿用聊天历史语义，每次请求重算历史，不宣称前缀缓存。"""
    from .util import make_normal_llm_model

    with process_termination_scope(), make_normal_llm_model(args) as model:
        print(f'backend={model.backend}, devices={model.devices}, logs={model.output}', file=sys.stderr)
        if args.prompt is not None:
            print(model.response(args.prompt, max_length=args.max_new_tokens))
            return
        history = []
        print("输入内容开始对话；clear 清空历史，stop 或 Ctrl-D 退出。", file=sys.stderr)
        while True:
            try:
                query = input('\nUser：')
            except EOFError:
                return
            if query.strip() == 'stop':
                return
            if query.strip() == 'clear':
                history.clear()
                continue
            if not query.strip():
                continue
            print('AI: ', end='', flush=True)
            stream = model.stream_response(query, history=history, max_length=args.max_new_tokens)
            text = ''
            try:
                for delta in stream:
                    text += delta
                    print(delta, end='', flush=True)
            finally:
                stream.close()
            print()
            history.append((query, text))


def run_server(args):
    """正式 server/serve 的进程后端；复用已有服务协议，模型创建统一走工厂。"""
    from .util import make_normal_llm_model
    from .qwen3_process_server import serve_model

    with process_termination_scope(), make_normal_llm_model(args) as model:
        return serve_model(model, model.hf_tokenizer, model.model_path, args.model_name or str(model.model_path),
                           model.output, host=args.host, port=args.port, queue_size=args.tp_queue_size,
                           request_timeout=args.tp_request_timeout)
