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
    model: str
    layers: int
    kv_heads: int
    head_dim: int
    dtype: str
    tp_size: int
    storage: str
    page_size: int

    def __post_init__(self):
        return _core.invoke('protocol.Layout.__post_init__', locals())

    @property
    def layout_id(self):
        return _core.invoke('protocol.Layout.layout_id', locals())

    def compatible(self, other):
        return _core.invoke('protocol.Layout.compatible', locals())


@dataclass(frozen=True)
class Region:
    rank: int
    device: str
    layer: int
    component: str
    token_begin: int
    token_end: int
    head_begin: int
    head_end: int
    memory: str
    allocation_bytes: int
    offset: int
    token_stride: int
    head_stride: int

    def validate(self, layout, begin, end):
        return _core.invoke('protocol.Region.validate', locals())

    def byte_offset(self, token, head):
        return _core.invoke('protocol.Region.byte_offset', locals())


@dataclass(frozen=True)
class Manifest:
    version: int
    identity: Identity
    owner: Peer
    layout: Layout
    token_begin: int
    token_end: int
    prefix_digest: str
    regions: Tuple[Region, ...]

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
