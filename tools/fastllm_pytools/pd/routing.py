"""服务级路由、健康状态和缓存目录；与模型内部 DP 调度解耦。"""

from . import _core
from collections import OrderedDict
from dataclasses import dataclass, field
import time


POLICIES = ("round_robin", "random", "power_of_two", "cache_aware", "kv_aware",
            "consistent_hash", "sticky_least_loaded", "rendezvous_hash")


@dataclass
class Worker:
    """/**
     * 保存 Router 注册表中一个服务实例的选路状态。
     * 这里的 Worker 是 P、D 或完整推理服务，不是实例内部的 TP worker。
     * C++ 注册表在锁内维护健康、负载和缓存信息；boot 用于隔离重启前的旧消息。
     */"""

    name: str  # 注册时提供的服务实例名，作为 Registry 内的查找键。
    url: str  # 该服务的 HTTP 基础地址，供 Router 发送控制和推理请求。
    role: str  # 服务角色：p、d 或 full，用于按职责筛选候选。
    model: str  # 注册的部署模型标识，必须与选路请求的模型标识匹配。
    boot: str  # 服务本次启动标识；重启后更换，用于拒绝旧探测、负载及缓存消息。
    healthy: bool = False  # 连续成功达到阈值后置真，连续失败达到阈值后置假；假时不选用。
    failures: int = 0  # 连续健康探测失败次数；收到成功结果时清零。
    successes: int = 0  # 连续健康探测成功次数；收到失败结果时清零。
    inflight: int = 0  # Router 尚未释放的选路租约数；不是后端当前执行批次的请求数。
    backend_load: object = None  # 后端上报的未完成请求数；power_of_two 在未知或过期时回退到 inflight。
    load_at: float = 0.0  # 最近接受负载上报时的注册表时钟秒数，默认使用单调时钟。
    history: OrderedDict = field(default_factory=OrderedDict)  # 前缀键 → 历史 Token 序列；用于 cache_aware，不证明 KV 驻留。
    cached: dict = field(default_factory=dict)  # 缓存键 → 后端发布的 Token 序列；供 kv_aware 使用。
    cache_sequence: int = 0  # 缓存事件序号；事件缺口后置 -1 并清目录，收到重置或完整快照后恢复。


@dataclass(frozen=True)
class Lease:
    """/**
     * 标识 Router 一次服务选择产生的不可变计数租约。
     * Registry 据此找到选定服务，并在请求收尾时只扣减一次 inflight；
     * 这不是 KV 读取租约，不拥有模型或 GPU 内存。
     */"""

    worker: str  # 被选中的服务注册名，对应 Worker.name。
    boot: str  # 选择时的服务启动标识，防止旧租约扣减重启后实例的计数。
    ticket: int  # 本 Registry 每次选择时递增生成的票号，用于识别和去重释放。


class Registry:
    """/**
     * 原子管理健康候选、请求计数、会话绑定与缓存记录。
     * 未健康服务保留注册信息供持续探测；显式注销才删除。
     * inflight 按一次选路加一、响应或失败结束减一，重放 release 不重复扣减。
     */"""

    def __init__(self, *, policy="cache_aware", prefill_policy=None, decode_policy=None,
                 cache_threshold=0.3, balance_absolute=64, balance_relative=1.5,
                 failure_threshold=3, success_threshold=2, session_ttl=7200,
                 history_limit=4096, load_ttl=10, clock=time.monotonic, rng=None):
        return _core.invoke('routing.Registry.__init__', locals())

    def register(self, name, url, role, model, boot):
        return _core.invoke('routing.Registry.register', locals())

    def unregister(self, name):
        return _core.invoke('routing.Registry.unregister', locals())

    def health_result(self, name, boot, success):
        return _core.invoke('routing.Registry.health_result', locals())

    def update_load(self, name, boot, count):
        return _core.invoke('routing.Registry.update_load', locals())

    def cache_event(self, name, boot, sequence, operation, key, tokens=()):
        return _core.invoke('routing.Registry.cache_event', locals())

    def cache_snapshot(self, name, boot, entries):
        return _core.invoke('routing.Registry.cache_snapshot', locals())

    @staticmethod
    def _prefix(tokens, entries):
        return _core.invoke('routing.Registry._prefix', locals())

    @staticmethod
    def _hash(text):
        return _core.invoke('routing.Registry._hash', locals())

    def select(self, role, model, tokens=(), session=None, *, exclude=()):
        return _core.invoke('routing.Registry.select', locals())

    def worker(self, lease):
        return _core.invoke('routing.Registry.worker', locals())

    def release(self, lease):
        return _core.invoke('routing.Registry.release', locals())

    def snapshot(self):
        return _core.invoke('routing.Registry.snapshot', locals())
