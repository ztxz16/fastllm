"""PD 控制消息的有界 JSON 协议与不可变身份；不承载 KV 数据。"""

from . import _core
from dataclasses import dataclass
from typing import Tuple


VERSION = 1
MAX_META_BYTES = 16 * 1024 * 1024
MAX_REGIONS = 131072
DTYPE_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4}


class ProtocolError(ValueError):
    """控制消息在提交任何 GPU 读写前被拒绝。"""


def integer(value, name, minimum=0, maximum=(1 << 63) - 1):
    return _core.invoke('protocol.integer', locals())


def identifier(value, name):
    return _core.invoke('protocol.identifier', locals())


def new_id():
    return _core.invoke('protocol.new_id', locals())


def _object(cls, value):
    return _core.invoke('protocol._object', locals())


def ipc_handle(value):
    return _core.invoke('protocol.ipc_handle', locals())


@dataclass(frozen=True)
class Peer:
    """/**
     * 描述一个服务实例的身份，供 KV 交接识别源端、目标端及实例重启。
     * 实例名称可跨重启保留，启动标识区分同名服务的不同启动，防止旧消息作用于新实例。
     * 主机标识用于当前单机传输的同主机校验；此对象不保存服务 URL 或 GPU 编号。
     * frozen=True 禁止创建后常规修改字段，服务重启应创建携带新启动标识的对象。
     */"""

    instance: str  # 服务实例名称；正式 CLI 使用指定名称或默认的“角色-端口”，跨重启可不变。
    boot: str  # 本次服务启动的唯一标识，每次启动重新生成；不是操作系统进程 PID。
    host: str  # 主机本次启动的标识；正式 CLI 取 Linux boot_id 的 SHA-256 摘要，主机重启后变化。

    def __post_init__(self):
        return _core.invoke('protocol.Peer.__post_init__', locals())


@dataclass(frozen=True)
class Identity:
    """/**
     * 保存一次 KV 交接的完整身份，用于请求登记、元信息校验与资源释放核对。
     * 请求 ID 标识所属请求，传输 ID 区分具体交接；重试使用新的传输 ID。
     * 源端和目标端按 KV 数据流向确定，D→P 回传时源端是 D、目标端是 P。
     * frozen=True 禁止创建后常规修改字段；核对身份时比较全部字段。
     */"""

    request: str  # 本次交接所属的请求 ID。
    transfer: str  # 本次交接的传输 ID，用于查找传输任务及请求记录。
    source: Peer  # KV 源端身份，包含实例标识、启动标识和主机标识。
    target: Peer  # KV 目标端身份，包含实例标识、启动标识和主机标识。
    direction: str  # 数据方向：p_to_d 为正常交接，d_to_p 为历史 KV 回传。
    mode: str  # 传输方式：push 由源端推送，pull 由目标端拉取；当前回传只支持 pull。

    def __post_init__(self):
        return _core.invoke('protocol.Identity.__post_init__', locals())


@dataclass(frozen=True)
class Layout:
    """/**
     * 描述一个执行副本的 KV 逻辑形状、数据类型及物理存储方式。
     * 本端副本按模型配置与执行后端生成，随 Manifest 交给对端做兼容性校验和映射。
     * 每层 K、V 的逻辑形状均为 [Token 数, kv_heads, head_dim]；头数是全模型范围，
     * 各 rank 实际持有的头区间由 Region 描述，TP 大小不包含其他 DP 副本。
     * 两端模型、层数、KV 头数、头维度与类型必须一致；TP 大小、连续/分页布局可以不同。
     * frozen=True 固定本次布局描述；对象不分配或持有 KV 内存，非法配置在构造时拒绝。
     */"""

    model: str  # 部署的模型标识，由执行副本提供，用于拒绝不同模型之间的 KV 交接。
    layers: int  # 模型总层数，范围 1～4096；Region.layer 使用从 0 开始的层编号。
    kv_heads: int  # 每层全局 KV 头数，范围 1～65536；不是单 rank 的本地头数或 Query 头数。
    head_dim: int  # 每个 KV 头的元素数量，范围 1～65536；向量字节数需再乘 dtype 的元素字节数。
    dtype: str  # KV 元素类型：float16、bfloat16 或 float32；当前交接要求两端类型相同。
    tp_size: int  # 本次选中副本的 KV rank 数，范围 1～64，用于校验 Region.rank。
    storage: str  # 物理布局：continuous 为连续 KV，paged 为分页 KV；实际地址由 Region 给出。
    page_size: int  # 每页容纳的 Token 数，范围 0～1048576；paged 必须大于 0，continuous 可为 0。

    def __post_init__(self):
        return _core.invoke('protocol.Layout.__post_init__', locals())

    @property
    def layout_id(self):
        return _core.invoke('protocol.Layout.layout_id', locals())

    def compatible(self, other):
        return _core.invoke('protocol.Layout.compatible', locals())


@dataclass(frozen=True)
class Region:
    """/**
     * 描述一个 rank 上某层 K 或 V 的逻辑矩形及其 CUDA IPC 内存位置。
     * 本地 worker 导出真实内存信息，服务封装后交给映射与拷贝后端；同一分配可对应多个区域。
     * 逻辑形状为 [token_end-token_begin, head_end-head_begin, layout.head_dim]，
     * Token 和 Head 均使用左闭右开的全局区间，每个 Head 的 head_dim 个元素连续存储。
     * 元素类型取自 Layout；offset、容量和两个 stride 均以字节为单位，地址计算为：
     * IPC 分配基址 + offset + (token-token_begin)*token_stride + (head-head_begin)*head_stride。
     * frozen=True 固定地址描述；区域本身不拥有内存，也不代表 KV 已就绪或已取得读取占用。
     * 实际访问结束前须由资源管理保留相应内存；validate/Manifest 构造校验边界、对齐与行重叠。
     */"""

    rank: int  # 本次副本内的 KV rank，范围 [0, layout.tp_size)；不是 DP 副本编号。
    device: str  # 持有这段内存的 GPU UUID，用于跨进程定位设备；不是进程内 CUDA 序号。
    layer: int  # 模型层编号，范围 [0, layout.layers)。
    component: str  # KV 分量，只能为 k 或 v；一条区域描述只对应其中一种。
    token_begin: int  # 本区域起始 Token 的逻辑位置，包含该位置，且不得早于 Manifest 的起点。
    token_end: int  # 本区域结束 Token 的逻辑位置，不包含该位置；须大于起点且不越过 Manifest 终点。
    head_begin: int  # 本区域起始 KV 头的全局编号，包含该头，最小为 0。
    head_end: int  # 本区域结束 KV 头的全局编号，不包含该头；须大于起点且不超过 layout.kv_heads。
    memory: str  # 64 字节 CUDA IPC 内存句柄的 Base64 编码；不存 KV 内容，也不能替代传输身份校验。
    allocation_bytes: int  # 该 IPC 句柄对应整块内存分配的字节数，大于 0；用于防止区域地址越界。
    offset: int  # (token_begin, head_begin) 向量相对分配基址的字节偏移，可为 0。
    token_stride: int  # 同一个头前进一个 Token 的字节步长，至少容纳一个完整 Head 向量。
    head_stride: int  # 同一个 Token 前进一个 KV 头的字节步长，至少容纳一个完整 Head 向量。

    def validate(self, layout, begin, end):
        return _core.invoke('protocol.Region.validate', locals())

    def byte_offset(self, token, head):
        return _core.invoke('protocol.Region.byte_offset', locals())


@dataclass(frozen=True)
class Manifest:
    """/**
     * 汇总交接一端的 KV 元信息，供 P/D 通过 JSON 交换并生成跨 rank 拷贝映射。
     * 源端和目标端各自描述本端区域；P→D 时 P 为源、D 为目标，历史回传时角色相反。
     * 本端执行副本生成区域后封装身份、布局和 Token 前缀摘要，接收端解析并校验字段。
     * 构造时校验本端区域是否合法；两端身份匹配、目标完整覆盖与重复区域由映射阶段继续检查。
     * 只裁剪传输后缀时仍保留完整上下文的前缀摘要，不能仅凭相同后缀判断 KV 可复用。
     * frozen=True 固定元信息快照；对象和 JSON 不承载 KV 数据，也不延长底层内存生命周期。
     * 元信息可先于 KV 计算完成生成，实际传输仍须取得必要占用并等待源数据就绪。
     */"""

    version: int  # 元信息协议版本，当前只接受 1；不是模型或 CUDA 版本。
    identity: Identity  # 本次交接的完整身份；源、目标描述必须使用同一身份。
    owner: Peer  # 本描述所属的服务，必须是 identity.source 或 identity.target。
    layout: Layout  # 本端副本的模型语义和存储布局，供区域校验及跨端兼容性检查。
    token_begin: int  # 本次描述覆盖的起始逻辑 Token 位置，包含该位置；只传后缀时可大于 0。
    token_end: int  # 覆盖范围的结束位置，不包含该位置；必须大于 token_begin。
    prefix_digest: str  # 从位置 0 到 token_end 的 Token ID 前缀 SHA-256，64 个小写十六进制字符；不是 KV 校验和。
    regions: Tuple[Region, ...]  # 本端各 rank/层/K或V 的区域元组，数量 1～131072；实际内存由本端 worker 管理。

    def __post_init__(self):
        return _core.invoke('protocol.Manifest.__post_init__', locals())

    def to_json(self):
        return _core.invoke('protocol.Manifest.to_json', locals())

    @classmethod
    def from_json(cls, payload):
        return _core.invoke('protocol.Manifest.from_json', locals())


def token_digest(tokens):
    return _core.invoke('protocol.token_digest', locals())


def prefix_manifest(manifest, identity, owner, tokens):
    return _core.invoke('protocol.prefix_manifest', locals())


def suffix_manifest(manifest, begin):
    return _core.invoke('protocol.suffix_manifest', locals())
