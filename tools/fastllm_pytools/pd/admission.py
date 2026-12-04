"""KV 容量承诺、等待队列与本地抢占决策；不直接释放原生 KV。"""

from . import _core
from dataclasses import dataclass, field
import time


@dataclass
class Allocation:
    """/**
     * 保存 Admission 管理的一份 KV 容量账目。
     * C++ 准入逻辑按 Token 槽记录实际用量和增长承诺，计算/传输保护另记引用次数。
     * 本对象不拥有原生 KV 页，移除账目不能代替执行器解除实际资源占用。
     */"""

    key: str  # 调用方提供的池内分配键；用于定位同一请求的容量账目。
    used: int  # 已计入的实际 KV Token 槽数，随生成增长。
    growth: int  # 为后续生成预留、尚未使用的 Token 槽数，也计入准入承诺。
    state: str = "receiving"  # 初始接收态；ready 后为 running，cache 后为 cached。
    pins: int = 0  # 计算或传输的保护计数；pin/unpin 增减，非零时禁止回收该账目。
    touched: float = 0.0  # 准入、就绪、增长或转缓存时的 clock 秒数；默认采用单调时钟。
    resume: dict = field(default_factory=dict)  # 预留的恢复信息；当前准入逻辑不填充或执行它。


class Admission:
    """/**
     * 按 Token 槽计费，同一池必须采用相同每 Token KV 字节数。
     * used 是实际 KV，growth 是尚未分配的准入承诺；计算与传输 pin 禁止抢占。
     * 淘汰和抢占返回候选 key，调用者确认原生资源已解除后才能 retire。
     */"""

    def __init__(self, capacity, growth=512, *, clock=time.monotonic):
        return _core.invoke('admission.Admission.__init__', locals())

    @property
    def available(self):
        return _core.invoke('admission.Admission.available', locals())

    def request(self, key, tokens, *, decode=True, remaining=None):
        return _core.invoke('admission.Admission.request', locals())

    def ready(self, key):
        return _core.invoke('admission.Admission.ready', locals())

    def grow(self, key, count=1, *, remaining=None):
        return _core.invoke('admission.Admission.grow', locals())

    def pin(self, key):
        return _core.invoke('admission.Admission.pin', locals())

    def unpin(self, key):
        return _core.invoke('admission.Admission.unpin', locals())

    def cache(self, key):
        return _core.invoke('admission.Admission.cache', locals())

    def victim(self):
        return _core.invoke('admission.Admission.victim', locals())

    def retire(self, key):
        return _core.invoke('admission.Admission.retire', locals())
