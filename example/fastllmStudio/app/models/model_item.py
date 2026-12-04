import uuid
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class ModelLaunchConfig:
    """/**
     * 保存 Studio 中一个模型条目的服务启动参数。
     * 随 ModelItem 序列化保存，启动管理器据此构造命令；本配置不持有服务进程。
     */"""

    device: str = ""  # 推理设备参数；空字符串时不传 --device，使用推理入口默认值。
    threads: int = 4  # 启动命令使用的 CPU 线程数，默认 4。
    dtype: str = "auto"  # 模型权重类型参数；auto 表示由推理入口决定。
    port: int = 0  # HTTP 端口；大于 0 时固定使用，否则由启动管理器寻找空闲端口。
    model_name: str = ""  # API 暴露的模型名；为空时使用所属 ModelItem.name。

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelLaunchConfig":
        return cls(
            device=d.get("device", ""),
            threads=d.get("threads", 4),
            dtype=d.get("dtype", "auto"),
            port=d.get("port", 0),
            model_name=d.get("model_name", ""),
        )


@dataclass
class ModelItem:
    """/**
     * 保存 Studio 模型仓库中的一个持久化条目。
     * ModelStore 管理条目的新增、编辑和保存；条目仅描述本地模型位置及启动配置，
     * 不表示权重已加载，也不拥有 GPU 资源。
     */"""

    model_id: str = field(default_factory=lambda: str(uuid.uuid4()))  # 新条目生成的 UUID，读回时保留；不是 API 模型名。
    name: str = ""  # 界面显示名称，也是未配置 API 模型名时的默认名称。
    path: str = ""  # 本地模型文件或目录路径，交给启动管理器使用。
    source: str = "local"  # 条目来源标记，如 local（本地导入）或 market（模型市场下载）。
    launch_config: ModelLaunchConfig = field(default_factory=ModelLaunchConfig)  # 此条目独立持有的可编辑启动配置。

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "path": self.path,
            "source": self.source,
            "launch_config": self.launch_config.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ModelItem":
        lc = ModelLaunchConfig.from_dict(d.get("launch_config", {}))
        return cls(
            model_id=d.get("model_id", str(uuid.uuid4())),
            name=d.get("name", ""),
            path=d.get("path", ""),
            source=d.get("source", "local"),
            launch_config=lc,
        )
