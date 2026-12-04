"""按逻辑 Token/KV head 区间映射 TP 分片与分页/连续存储。"""

from . import _core
from dataclasses import dataclass
from .protocol import Manifest, Region


@dataclass(frozen=True)
class Copy:
    """/**
     * 描述源、目标 KV 区域交集中一次拷贝的逻辑矩形。
     * C++ 映射器生成不可变计划，传输后端再按两端的偏移和步长执行拷贝。
     * 本对象只引用区域描述，不分配显存，也不代表拷贝已经提交或完成。
     */"""

    source: Region  # 本次拷贝读取的源区域，包含 rank、层、K/V 分量及存储布局。
    target: Region  # 本次拷贝写入的目标区域；可与源区域采用不同 TP 分片或步长。
    token_begin: int  # 全局逻辑 Token 区间起点，包含该位置。
    token_end: int  # 全局逻辑 Token 区间终点，不包含该位置。
    head_begin: int  # 全局 KV Head 区间起点，包含该 Head。
    head_end: int  # 全局 KV Head 区间终点，不包含该 Head。
    vector_bytes: int  # 一个 Token 的一个 KV Head 向量字节数，即 head_dim × 元素字节数。

    @property
    def bytes(self):
        return _core.invoke('mapping.Copy.bytes', locals())


def plan_transfer(source: Manifest, target: Manifest):
    return _core.invoke('mapping.plan_transfer', locals())
