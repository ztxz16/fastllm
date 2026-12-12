"""CPU 权重卸载的启动参数。只解析配置，实际放置、复制与换入均由原生模型执行。"""

import argparse
import math
import os
import re
import json
from pathlib import Path


BUDGET = ('cpu_offload_gb', 'cpu_offload_params', 'offload_backend')
GROUP = ('offload_group_size', 'offload_num_in_group', 'offload_prefetch_step')
PAGING = ('enable_paged_experts', 'paged_experts_host_memory_gb',
          'paged_experts_num_resident', 'paged_experts_enable_disk')
OPTIONS = ('enable_cpu_weight_offload',) + BUDGET + GROUP + PAGING


class ParallelBackendAction(argparse.Action):
    """记录用户显式选择的执行器，使 CPU 卸载能够区分缺省和强制 thread。"""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        namespace._explicit_tp_backend = True


def resolve_backend(args):
    """启动前选择具有权重管理器的 CUDA worker；保留显式指定的并行后端约束。"""
    cfg = configuration(args)
    if not cfg:
        return
    if getattr(args, 'tp_backend', 'thread') not in ('process', 'thread'):
        raise ValueError('--tp-backend must be process or thread')
    explicit_thread = getattr(args, '_explicit_tp_backend', False)
    distributed = (getattr(args, 'role', 'full') != 'full'
                   or any(getattr(args, key, 1) != 1 for key in ('dp', 'ep', 'attention_dp'))
                   or str(getattr(args, 'tp', '') or '') not in ('', '0', '1'))
    if getattr(args, 'tp_backend', 'thread') == 'thread' and (explicit_thread or getattr(args, 'max_batch', -1) > 1):
        if cfg['mode'] == 'paged' or distributed:
            raise ValueError('paged experts and distributed weight offload require --tp-backend process')
        model = Path(getattr(args, 'path', '') or getattr(args, 'model', '') or '.').expanduser() / 'config.json'
        model_config = json.loads(model.read_text()) if model.is_file() else {}
        if model_config.get('model_type') != 'qwen3' or model_config.get('quantization_config'):
            raise ValueError('thread weight offload requires a local dense Qwen3 safetensors model')
        device = getattr(args, 'device', None) or 'cuda:0'
        if device == 'cuda':
            device = 'cuda:0'
        if not re.fullmatch(r'cuda:[0-9]+', device):
            raise ValueError('thread weight offload requires one CUDA device')
        if (getattr(args, 'low', False) or getattr(args, 'cuda_graph', False) or
                os.getenv('FASTLLM_CUDA_GRAPH', '').lower() not in ('', '0', 'false', 'off')):
            raise ValueError('thread weight offload requires CUDA embedding and Eager execution')
        for key in ('dtype', 'atype'):
            dtype = getattr(args, key, 'auto')
            if dtype not in ('float16', 'float32', 'bfloat16', 'auto'):
                raise ValueError('thread weight offload requires floating-point weights and activations')
            if dtype == 'auto':
                setattr(args, key, 'float16')
        args.device, args.cuda_embedding, args.tp = device, True, ''
        return
    args.tp_backend = 'process'
    if not getattr(args, 'tp', ''):
        args.tp = '1'


def add_arguments(parser):
    group = parser.add_argument_group('CPU 权重卸载', '省略总开关时沿用原权重加载方式')
    for key, settings in (
        ('enable_cpu_weight_offload', dict(action='store_true', help='启用 CPU 权重卸载')),
        ('cpu_offload_gb', dict(type=float, help='每张 GPU 的 CPU 常驻权重预算（GiB）')),
        ('cpu_offload_params', dict(nargs='+', help='按点分名称片段筛选预算内参数')),
        ('offload_backend', dict(choices=('copy', 'uva'), help='普通卸载读取方式，默认 copy')),
        ('offload_group_size', dict(type=int, help='每组层数，0 关闭分组')),
        ('offload_num_in_group', dict(type=int, help='每组卸载末尾层数，默认 1')),
        ('offload_prefetch_step', dict(type=int, help='按实际卸载层计的预取距离，默认 1')),
        ('enable_paged_experts', dict(action='store_true', help='开启单 GPU 路由专家分页')),
        ('paged_experts_host_memory_gb', dict(type=float, help='所有分页层合计的 CPU 缓存 GiB')),
        ('paged_experts_num_resident', dict(help='每层 GPU 专家槽数，默认 auto')),
        ('paged_experts_enable_disk', dict(action='store_true', help='启用可持久化的专家磁盘层')),
    ):
        group.add_argument('--' + key.replace('_', '-'), default=argparse.SUPPRESS, **settings)


def _bytes(value, flag):
    if type(value) not in (int, float) or not 0 <= value < 2**34 or not math.isfinite(value):
        raise ValueError(f'{flag} requires a finite nonnegative GiB value below 2^34')
    return int(value * (1 << 30))


def configuration(args):
    """按显式出现的选项检查模式和依赖，返回每个模型实例独立的原生配置。"""
    explicit = set(vars(args)).intersection(OPTIONS)
    enabled = getattr(args, 'enable_cpu_weight_offload', False)
    if type(enabled) is not bool:
        raise ValueError('--enable-cpu-weight-offload must be boolean')
    families = [keys for keys in (BUDGET, GROUP, PAGING) if explicit.intersection(keys)]
    if families and not enabled:
        raise ValueError('--enable-cpu-weight-offload is required for explicit offload options')
    if len(families) > 1:
        raise ValueError('conflicting CPU weight offload modes: ' + ', '.join(sorted(explicit)))
    if not families:
        return {}
    if families[0] == BUDGET:
        if 'cpu_offload_gb' not in explicit:
            raise ValueError('--cpu-offload-gb is required for ordinary weight offload')
        budget = _bytes(args.cpu_offload_gb, '--cpu-offload-gb')
        backend = getattr(args, 'offload_backend', 'copy')
        if backend not in ('copy', 'uva'):
            raise ValueError('--offload-backend must be copy or uva')
        names = getattr(args, 'cpu_offload_params', [])
        if (not isinstance(names, list) or ('cpu_offload_params' in explicit and not names) or
                any(not isinstance(n, str) or any(not s or s.strip() != s for s in n.split('.'))
                    for n in names)):
            raise ValueError('--cpu-offload-params requires nonempty dotted parameter names')
        return dict(mode=backend, budget=str(budget), params=list(dict.fromkeys(names)))
    if families[0] == GROUP:
        n = getattr(args, 'offload_group_size', 0)
        m = getattr(args, 'offload_num_in_group', 1)
        s = getattr(args, 'offload_prefetch_step', 1)
        if n == 0 and type(n) is int and explicit.intersection(GROUP) == {'offload_group_size'}:
            return {}
        if any(type(v) is not int or not 1 <= v <= 2147483647 for v in (n, m, s)) or m > n:
            raise ValueError('require --offload-group-size >= --offload-num-in-group >= 1 and --offload-prefetch-step >= 1')
        return dict(mode='prefetch', group=n, count=m, step=s)

    if getattr(args, 'enable_paged_experts', False) is not True:
        raise ValueError('--enable-paged-experts is required for paging options')
    if any(getattr(args, key, 1) != 1 for key in ('dp', 'pp', 'ep', 'attention_dp')):
        raise ValueError('--enable-paged-experts requires a single GPU on this service')
    tp = getattr(args, 'tp', '')
    if tp not in (None, '', '0', 0, '1', 1):
        if tp != 'auto':
            raise ValueError('--enable-paged-experts requires TP=1')
        from .process_tp import process_devices
        if len(process_devices(tp).split(',')) != 1:
            raise ValueError('--enable-paged-experts requires TP=1')
    resident = getattr(args, 'paged_experts_num_resident', 'auto')
    if resident != 'auto':
        if type(resident) not in (str, int) or not str(resident).isascii() or not str(resident).isdigit() or not 1 <= int(resident) <= 2147483647:
            raise ValueError('--paged-experts-num-resident must be auto or a positive integer')
        resident = int(resident)
    disk = getattr(args, 'paged_experts_enable_disk', False)
    if type(disk) is not bool:
        raise ValueError('--paged-experts-enable-disk must be boolean')
    for key in ('tokens', 'max_context_length'):
        value = getattr(args, key, -1)
        if type(value) is not int or (value != -1 and not 1 <= value <= 2147483647):
            raise ValueError(f'--{key.replace("_", "-")} must be -1 or a positive int32')
    cfg = dict(mode='paged', resident=resident, disk=disk,
               tokens=getattr(args, 'tokens', -1), context=getattr(args, 'max_context_length', -1))
    if 'paged_experts_host_memory_gb' in explicit:
        cfg['budget'] = str(_bytes(args.paged_experts_host_memory_gb, '--paged-experts-host-memory-gb'))
    return cfg


def expert_cache_file(args, model, layout):
    """用源分片身份、变更时间及执行布局隔离可重启的专家缓存。"""
    import hashlib
    root = Path(model).expanduser().resolve(strict=True)
    index = root / 'model.safetensors.index.json'
    files = [root / 'config.json']
    if index.is_file():
        shards = set(json.loads(index.read_text())['weight_map'].values())
        files.extend(root / name for name in sorted(shards))
        files.append(index)
    else:
        files.append(root / 'model.safetensors')
    signature = [str(root), layout]
    for file in files:
        st = file.stat()
        signature.append((str(file.relative_to(root)), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
    key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
    cache = (getattr(args, 'cache_dir', '') or os.getenv('FASTLLM_CACHEDIR') or
             os.path.join(os.getenv('XDG_CACHE_HOME', os.path.expanduser('~/.cache')), 'fastllm'))
    return str(Path(cache).expanduser().resolve() / 'paged_experts' / (key + '.bin'))


def worker_environment(args, environment=None):
    """只在新建 worker 的私有环境中传递配置，避免不同模型及 P/D 服务相互污染。"""
    env = dict(os.environ if environment is None else environment)
    env.pop('FASTLLM_WORKER_WEIGHT_OFFLOAD', None)
    cfg = configuration(args)
    if cfg:
        threads = getattr(args, 'threads', -1)
        if type(threads) is not int or threads == 0 or threads < -1:
            raise ValueError('--threads must be -1 or a positive integer')
        cfg['readers'] = 2 if threads == -1 else min(threads, 32)
    if cfg.get('disk'):
        model = getattr(args, 'path', '') or getattr(args, 'model', '')
        cfg['file'] = expert_cache_file(args, model, 'process-fp16-v1')
    if cfg:
        env['FASTLLM_WORKER_WEIGHT_OFFLOAD'] = json.dumps(cfg)
    return env
