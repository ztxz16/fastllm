"""D 解码结束后的有期限 KV 保留；空闲绑定与 KV 生命周期相互独立。"""

from . import _core
from dataclasses import dataclass, field
import time
import threading
from .protocol import Manifest


@dataclass
class Retained:
    """/**
     * 保存 D 解码结束后供后续 D→P 拉取的历史 KV 登记。
     * History 的 C++ 逻辑管理期限和读者；到期后拒绝新读取，已有读取结束后
     * 才调用外部释放回调。本记录持有描述与回调，不直接分配或释放 GPU 内存。
     */"""

    manifest: object  # D 保留的源 KV Manifest；描述可复用范围及其导出身份。
    tokens: tuple  # 已有 KV 对应的 Token ID 序列，用于核对请求的共同前缀。
    expires: float  # 保留截止时间，使用 History.clock 的秒数（默认单调时钟）；读取不续期。
    release: object  # 到期或关闭且无读者时调用的无参回调，用于解除历史 KV 的实际占用。
    readers: dict = field(default_factory=dict)  # 传输 ID → 获准读取的前缀 Manifest；结束读取时移除。


class History:
    def __init__(self, peer, ttl=480, *, clock=time.monotonic):
        return _core.invoke('history.History.__init__', locals())

    def retain(self, ticket, manifest, tokens, release):
        return _core.invoke('history.History.retain', locals())

    def acquire(self, ticket, identity, tokens):
        return _core.invoke('history.History.acquire', locals())

    def release(self, ticket, identity):
        return _core.invoke('history.History.release', locals())

    def expire(self):
        return _core.invoke('history.History.expire', locals())

    def close(self):
        return _core.invoke('history.History.close', locals())
