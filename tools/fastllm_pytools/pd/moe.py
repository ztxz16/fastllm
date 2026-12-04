"""Attention DP/EP 的 PD 接口；所有 rank 的计算仍由一个原生联合轮次驱动。"""

from . import _core

from collections import deque
from dataclasses import dataclass, field
import threading
import json

from ..qwen_moe_process_session import RoundTransport
from ..qwen3_process_chat import validate_request
from .protocol import new_id


@dataclass
class Call:
    """/**
     * 保存提交给 MoePDGroup 联合轮次队列的一次原生 PD 调用。
     * 服务调用线程等待结果，C++ 组调度逻辑填写结果或异常并唤醒调用方。
     * 它是 CPU 线程间的控制记录，不允许某个 rank 绕过组调度单独进入 EP 通信。
     */"""

    rank: int  # 本组中接收命令的 Attention 副本 rank，由调用方指定。
    request: dict  # 待执行的原生 PD 命令及参数，由组调度器加入对应联合轮次。
    done: threading.Event = field(default_factory=threading.Event)  # 结果或异常写入后置位；不表示必然成功。
    result: object = None  # 原生执行返回给该 rank 的结果；完成前为 None。
    error: object = None  # 执行或组故障产生的异常；非 None 时由等待调用方抛出。


class MoePDGroup:
    """/**
     * 一个 CPU 所有者串行处理整组控制流；可把不同 rank 的 Decode 合成一轮。
     * 存储命令也经同一队列，禁止服务线程直接跨过计算轮次写入 EP worker。
     */"""

    def __init__(self, *args, **kwargs):
        return _core.invoke('moe.MoePDGroup.__init__', locals())

    def __enter__(self):
        return _core.invoke('moe.MoePDGroup.__enter__', locals())

    def _run(self):
        return _core.invoke('moe.MoePDGroup._run', locals())

    def call(self, rank, request):
        return _core.invoke('moe.MoePDGroup.call', locals())

    def __exit__(self, exc_type, exc, traceback):
        return _core.invoke('moe.MoePDGroup.__exit__', locals())


class MoePDView:
    """/** 一个 Attention 副本的接口视图；内部始终经组协调器，不能独立进入 EP 通信。 */"""

    storage = "continuous"
    page_size = 0

    def __init__(self, owner, rank):
        return _core.invoke('moe.MoePDView.__init__', locals())

    @property
    def state(self):
        return _core.invoke('moe.MoePDView.state', locals())

    def pd_command(self, request):
        return _core.invoke('moe.MoePDView.pd_command', locals())

    def generate(self, request, *, cancel_event=None, on_token=None):
        return _core.invoke('moe.MoePDView.generate', locals())
