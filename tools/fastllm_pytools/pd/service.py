"""单机 P/D 控制服务；HTTP 只携带请求与 meta，CUDA IPC 搬运 KV。"""

from . import _core

from dataclasses import dataclass, field, asdict
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import queue
import sys
import threading
import time

from ..qwen3_process_chat import validate_request
from .cuda_ipc import CudaIPC
from .http import dumps, rpc
from .protocol import Identity, Peer, Layout, ProtocolError, Manifest, MAX_META_BYTES, _object, new_id, prefix_manifest, suffix_manifest
from .tasks import TransferManager, State
from .mapping import plan_transfer
from .history import History


def identity_from(value):
    return _core.invoke('service.identity_from', locals())


@dataclass
class Record:
    """/**
     * 保存本服务中一次请求尝试的身份、KV 元信息与生命周期状态。
     * P、D 各自维护本地记录，按传输 ID 查找；同一请求重试使用新的传输 ID。
     * Python 数据类承载状态，正式 C++ 服务逻辑负责更新、校验与释放控制；
     * 实际 KV 保存在 worker 管理的内存中，记录本身不存放 KV 数据。
     * 事件置位或进入终态不等于成功，使用方仍须检查错误、取消及在途访问。
     */"""

    identity: Identity  # 完整传输身份：请求/传输 ID、源/目标实例身份、方向与模式。
    request: dict  # 本次请求参数，包含输入 Token ID、生成长度及采样配置。
    peer_url: str  # 对端控制服务地址：P 记录 D 地址，D 记录 P 地址；完整服务可为空。
    replica: object = None  # 本地选中的执行副本；尚未选择时为 None。
    manifest: object = None  # 本端 KV 描述：P 的源区域或 D 的目标区域，不代表数据已就绪。
    remote: object = None  # 对端 KV 描述：push 时 P 保存 D 目标描述，pull 时 D 保存 P 源描述。

    cancelled: threading.Event = field(default_factory=threading.Event)  # 取消信号；唤醒等待并停止后续操作。
    ready: threading.Event = field(default_factory=threading.Event)  # KV 交接等待唤醒信号；错误路径也会置位。
    prepared: threading.Event = field(default_factory=threading.Event)  # 本端描述准备完成或失败，唤醒重复准备请求。
    error: str = ""  # 准备、计算、传输或控制通知的错误信息；空字符串表示尚未记录错误。
    started: bool = False  # 已向本地传输管理器登记任务，不保证 GPU 拷贝已开始。
    readers: int = 0  # P 的 pull 读取占用标记：D 申请时设 1，结束读取时设 0；不是 KV 页引用数。
    released: bool = False  # 本请求释放流程已完成；D 另行保留的历史 KV 可继续存在。
    generating: bool = False  # D 或完整服务正在执行本次生成流程，收尾后清零。
    complete: bool = False  # KV 交接已结束或确认排空，可能成功、失败或取消，不代表生成结束。
    completion_state: str = ""  # D 接收的 push 终态，用于核对重复通知是否一致。
    preparing: bool = False  # 已进入准备流程的防重标记；准备是否结束由 prepared 判断。
    prefill_done: bool = False  # P 的 Prefill 已完成；pull 时 D 从 P 的就绪响应同步此状态。
    ready_layers: set = field(default_factory=set)  # 已知就绪的源 (rank, layer)；来自 P 计算或 D 轮询。
    long_prompt: bool = False  # 输入长度达到长 Prompt 阈值，走逐层准备与交接路径。

    history: object = None  # 本次请求携带的历史 KV 回传凭据，供 P 向旧 D 申请复用。
    history_result: object = None  # D 生成后保留历史 KV 返回的凭据，供后续轮次使用。
    generation_done: bool = False  # 本次生成流程已经收尾；失败时也置位，防止重复启动。
    expires_at: float = 0.0  # 请求控制有效期的绝对截止时间（Unix 秒），不是历史 KV 保留时长。
    admitted: bool = False  # 已取得副本执行权；此后仍可能等待 KV 容量，不代表分配完成。
    source_stopped: bool = False  # P 已结束本次源端执行，可配合读取/传输状态判断能否释放。
    expected_layers: set = field(default_factory=set)  # 拷贝映射要求等待的源 (rank, layer) 集合。
    published_layers: set = field(default_factory=set)  # 已通知传输管理器就绪的源 (rank, layer)，用于去重。
    sealed: bool = False  # 已通知传输管理器源准备封口；完成仍须等所需拷贝结束。
    compute_active: bool = False  # P 的逐层 Prefill 执行流程尚未退出，阻止异常收尾过早结束副本。
    history_active: bool = False  # P 的历史 KV 拉取流程尚未排空，保护回传源/目标占用。
    local_reused: int = 0  # P 从本地前缀缓存恢复的 Token 数。
    remote_reused: int = 0  # P 从历史 D 额外恢复的 Token 数，不重复计入本地已复用前缀。

    pair: object = None  # 本次协商确定的 P/D 副本配对及布局信息，用于后续描述校验。
    pair_source_url: str = ""  # 配对绑定的 P 控制地址；用于重放校验及阻止绕过配对提前准备。
    pair_lock: object = field(default_factory=threading.RLock)  # 串行处理同一记录的配对协商。


class Service:
    """/**
     * 一个服务可包含多个独立 TP 副本；副本选择和交接任务分别管理。
     * 接收端保留权威目标 manifest；推送只接受已登记的目标，拉取只写本地目标。
     * 取消后的源 pin 等远端读取租约归还，目标等实际传输排空后才释放。
     */"""

    def __init__(self, role, peer, replicas, *, token, timeout=300, backend=None, long_threshold=512,
                 return_kv=False, retention=480, routing="load"):
        return _core.invoke('service.Service.__init__', locals())

    def _expire_history(self):
        return _core.invoke('service.Service._expire_history', locals())

    def _send_terminal(self, url, path, body):
        return _core.invoke('service.Service._send_terminal', locals())

    def _record(self, identity):
        return _core.invoke('service.Service._record', locals())

    def handshake(self, body):
        return _core.invoke('service.Service.handshake', locals())

    def _negotiate(self, record):
        return _core.invoke('service.Service._negotiate', locals())

    def _new(self, body):
        return _core.invoke('service.Service._new', locals())

    def _select_replica(self, record, candidates=None):
        return _core.invoke('service.Service._select_replica', locals())

    def topology(self, body):
        return _core.invoke('service.Service.topology', locals())

    def pair(self, body):
        return _core.invoke('service.Service.pair', locals())

    def reserve(self, body):
        return _core.invoke('service.Service.reserve', locals())

    def create(self, body):
        return _core.invoke('service.Service.create', locals())

    def _restore_history(self, record):
        return _core.invoke('service.Service._restore_history', locals())

    def _prefill_long(self, record):
        return _core.invoke('service.Service._prefill_long', locals())

    def _layer_ready(self, record, rank, layer):
        return _core.invoke('service.Service._layer_ready', locals())

    def readiness(self, identity):
        return _core.invoke('service.Service.readiness', locals())

    def _poll_source(self, record):
        return _core.invoke('service.Service._poll_source', locals())

    def register_target(self, manifest):
        return _core.invoke('service.Service.register_target', locals())

    def _start_push(self, record):
        return _core.invoke('service.Service._start_push', locals())

    def lease(self, identity, acquire):
        return _core.invoke('service.Service.lease', locals())

    def pull(self, source):
        return _core.invoke('service.Service.pull', locals())

    def _submit(self, record, source, target):
        return _core.invoke('service.Service._submit', locals())

    def _publish(self, record):
        return _core.invoke('service.Service._publish', locals())

    def _release_source(self, record):
        return _core.invoke('service.Service._release_source', locals())

    def received(self, identity, state, error=""):
        return _core.invoke('service.Service.received', locals())

    def _release_target(self, record):
        return _core.invoke('service.Service._release_target', locals())

    def _notify(self):
        return _core.invoke('service.Service._notify', locals())

    def cancel(self, identity):
        return _core.invoke('service.Service.cancel', locals())

    def generate(self, identity):
        return _core.stream('service.Service.generate', locals())

    def generate_full(self, body):
        return _core.stream('service.Service.generate_full', locals())

    def health(self):
        return _core.invoke('service.Service.health', locals())

    def evidence(self):
        return _core.invoke('service.Service.evidence', locals())

    def close(self):
        return _core.invoke('service.Service.close', locals())


def serve(service, host, port):
    """/** 运行带共享认证的内部服务；结果是持续 NDJSON，避免逐 Token 建连接。 */"""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, value, status=200):
            data = dumps(value)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _auth(self):
            return hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + service.token)

        def do_GET(self):
            if not self._auth():
                return self._send(dict(error="unauthorized"), 401)
            if self.path == "/internal/evidence":
                try:
                    return self._send(service.evidence())
                except Exception as error:
                    return self._send(dict(error=str(error)), 500)
            if self.path != "/health":
                return self._send(dict(error="not found"), 404)
            value = service.health()
            self._send(value, 200 if value["healthy"] else 503)

        def do_POST(self):
            identity = None
            streamed = False
            try:
                if not self._auth():
                    return self._send(dict(error="unauthorized"), 401)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_META_BYTES:
                    return self._send(dict(error="invalid body size"), 413)
                body = json.loads(self.rfile.read(size))
                if self.path == "/internal/handshake":
                    return self._send(service.handshake(body))
                if self.path == "/internal/topology":
                    return self._send(service.topology(body))
                if self.path == "/internal/pair":
                    return self._send(service.pair(body))
                if self.path == "/internal/reserve":
                    return self._send(service.reserve(body))
                if self.path == "/internal/full":
                    identity = identity_from(body["identity"])
                    iterator = service.generate_full(body)
                else:
                    iterator = None
                if self.path == "/internal/announce":
                    service._new(body)
                    return self._send(dict(accepted=True))
                if self.path in ("/internal/prefill", "/internal/prepare"):
                    expected = "/internal/prefill" if service.role == "p" else "/internal/prepare"
                    if self.path != expected:
                        raise ProtocolError("wrong service role")
                    return self._send(service.create(body))
                if self.path in ("/internal/register-target", "/internal/pull"):
                    manifest = Manifest.from_json(dumps(body["manifest"]))
                    result = service.register_target(manifest) if self.path.endswith("register-target") else service.pull(manifest)
                    return self._send(result)
                identity = identity_from(body["identity"])
                if self.path == "/internal/history/acquire":
                    manifest = service.history.acquire(body["ticket"], identity, body["token_ids"]) if service.return_kv else None
                    return self._send(dict(manifest=json.loads(manifest.to_json()) if manifest else None))
                if self.path == "/internal/history/release":
                    service.history.release(body["ticket"], identity)
                    return self._send(dict(released=True))
                if self.path == "/internal/lease":
                    if type(body["acquire"]) is not bool:
                        raise ProtocolError("acquire must be boolean")
                    return self._send(service.lease(identity, body["acquire"]))
                if self.path == "/internal/readiness":
                    return self._send(service.readiness(identity))
                if self.path == "/internal/received":
                    return self._send(service.received(identity, body["state"], body.get("error", "")))
                if self.path == "/internal/cancel":
                    return self._send(service.cancel(identity))
                if self.path not in ("/internal/generate", "/internal/full"):
                    return self._send(dict(error="not found"), 404)
                if iterator is None:
                    iterator = service.generate(identity)
                first = next(iterator)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                streamed = True
                self.wfile.write(dumps(first) + b"\n")
                self.wfile.flush()
                for event in iterator:
                    self.wfile.write(dumps(event) + b"\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                if identity is not None:
                    service.cancel(identity)
            except Exception as error:
                if not streamed:
                    self._send(dict(error=str(error)), 400 if isinstance(error, (ValueError, KeyError)) else 503)
                else:
                    self.wfile.write(dumps(dict(event="error", error=str(error))) + b"\n")
            finally:
                if "iterator" in locals() and iterator is not None:
                    iterator.close()

    server = ThreadingHTTPServer((host, port), Handler)
    listener = threading.Thread(target=server.serve_forever, daemon=True, name="ft-service-control")
    listener.start()
    try:
        while listener.is_alive():
            listener.join(1)
    finally:
        # 排空期间保持控制入口可达，让对端能够归还读取租约。
        # 未确认 GPU 排空时不退出模型上下文，不以超时为理由释放导出显存。
        while True:
            try:
                service.close()
                break
            except TimeoutError as error:
                print(f"PD shutdown quarantined: {error}; retaining workers and control endpoint", file=sys.stderr, flush=True)
        server.shutdown()
        server.server_close()
        listener.join()
