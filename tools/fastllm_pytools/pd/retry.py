"""Router 请求级重试；与 GPU 传输重发、D 本地抢占分别管理。"""

from . import _core
from dataclasses import dataclass
import random


@dataclass
class RetryBudget:
    """/**
     * 保存 Router 一次客户端请求的尝试次数、退避和截止限制。
     * C++ 逻辑在每次 begin 时生成新的传输 ID；这里控制重新处理整个请求，
     * 不控制 GPU 拷贝重发。已经响应客户端或被取消后，禁止开始新的尝试。
     */"""

    deadline: float  # 单调时钟上的绝对截止时间，单位秒，覆盖本请求的全部尝试。
    attempts: int = 1  # 允许的总尝试次数（含首次），范围 1..100；默认 1 表示不重试。
    base: float = 0.05  # 指数退避的初始秒数；实际等待在当前上限内随机取值。
    maximum: float = 2.0  # 每次随机退避的秒数上限，仍须满足整体截止时间。
    issued: int = 0  # 已成功 begin 的尝试次数；每次加一，用于限次和退避计算。
    responded: bool = False  # Router 确认已向客户端输出后置真，阻止重试造成重复输出。
    cancelled: bool = False  # Router 取消本请求时置真，阻止后续重试；不直接取消 GPU 任务。

    def __post_init__(self):
        return _core.invoke('retry.RetryBudget.__post_init__', locals())

    def begin(self, now=None):
        return _core.invoke('retry.RetryBudget.begin', locals())

    def delay(self, *, status=None, transport_error=False, now=None, rng=random):
        return _core.invoke('retry.RetryBudget.delay', locals())
