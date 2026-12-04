"""CPU 后台传输跟踪；调度器通过通知队列取得结果，后台线程不执行 TP/EP 通信。"""

from . import _core
from dataclasses import dataclass, field
from enum import Enum
from .protocol import Identity, Manifest, Peer


class State(str, Enum):
    WAITING = "waiting"
    TRANSFERRING = "transferring"
    READY = "ready"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class Completion:
    """/**
     * 保存传输管理器发给服务层的一次终态通知。
     * C++ 状态机在在途访问结束后入队；通知不可变，READY 只表示 KV 传输就绪，
     * 不代表模型生成完成，也不代表接收请求的全部 KV 引用已释放。
     */"""

    identity: Identity  # 此次请求与传输的完整身份，供服务层匹配本地记录。
    state: State  # 通知的终态：READY、CANCELLED 或 FAILED。
    error: str = ""  # 失败或取消原因；正常完成时为空。


@dataclass
class Task:
    """/**
     * 保存传输发起端的一次 KV 交接及异步拷贝进度。
     * push 由源端管理，pull 由目标端管理；C++ 状态机根据源层就绪通知提交拷贝，
     * 取消后停止新提交并等待在途访问结束，再解除传输保护和发送终态通知。
     * 区域描述和后端句柄由本记录跟踪，请求本身的 KV 生命周期仍由服务层管理。
     */"""

    identity: Identity  # register 时确定的完整交接身份，用于校验后续就绪、取消及查询。
    source: Manifest  # 经校验的源 KV 描述，决定读取区域与生产者 rank。
    target: Manifest  # 经校验的目标 KV 描述，决定写入区域与接收者 rank。
    copies: tuple  # 映射器生成的 Copy 计划；submitted 中的序号指向此元组。
    release: object  # 在途访问清空后执行的无参回调，只解除传输保护，不等于释放全部请求 KV。
    state: State = State.WAITING  # 初始等待；由状态机推进传输、取消及终态。
    ready: set = field(default_factory=set)  # 已就绪的 (源 rank, 层号)，由生产者通知写入。
    submitted: set = field(default_factory=set)  # 已提交的 Copy 序号，防止迟到或重复通知导致重拷贝。
    pending: dict = field(default_factory=dict)  # (源 rank, 层号, 目标 rank) → 在途句柄；确认结束后移除。
    final: bool = False  # seal 后置真，表示生产者不再发布新层；不等于全部拷贝完成。
    error: str = ""  # 取消或失败原因；非空时停止新增拷贝，仍须等待在途访问结束。
    notified: bool = False  # 发送终态通知时置真，避免重复入队；不是远端收到通知的确认。
    released: bool = False  # release 回调成功执行后置真，保证传输保护只解除一次。


class TransferManager:
    """/**
     * 按交接编号管理传输，不持有模型权重或调度计算的权限。
     * backend 提供 submit(copies)、query(handle)、retire(handle)；query 只有确认
     * 实际 GPU 访问结束才返回 True，失败时任务保留占用，不把异常当作完成。
     * release 回调只解除传输保护，接收 KV 的请求引用由调度器继续持有。
     */"""

    def __init__(self, owner: Peer, backend, *, poll_interval=0.002):
        return _core.invoke('tasks.TransferManager.__init__', locals())

    def register(self, source, target, release):
        return _core.invoke('tasks.TransferManager.register', locals())

    def publish_ready(self, identity, rank, layer, *, final=False):
        return _core.invoke('tasks.TransferManager.publish_ready', locals())

    def seal(self, identity):
        return _core.invoke('tasks.TransferManager.seal', locals())

    def cancel(self, identity, reason="cancelled"):
        return _core.invoke('tasks.TransferManager.cancel', locals())

    def status(self, identity):
        return _core.invoke('tasks.TransferManager.status', locals())

    def failures(self):
        return _core.invoke('tasks.TransferManager.failures', locals())

    def statistics(self):
        return _core.invoke('tasks.TransferManager.statistics', locals())

    def forget(self, identity):
        return _core.invoke('tasks.TransferManager.forget', locals())

    def _task(self, identity):
        return _core.invoke('tasks.TransferManager._task', locals())

    def _finish(self, task, state):
        return _core.invoke('tasks.TransferManager._finish', locals())

    def _advance(self, task):
        # 查询成功后才解除后端映射引用；CUDA 错误仍保留句柄及源/目标保护。
        return _core.invoke('tasks.TransferManager._advance', locals())

    def _run(self):
        return _core.invoke('tasks.TransferManager._run', locals())

    def close(self, timeout=None):
        return _core.invoke('tasks.TransferManager.close', locals())
