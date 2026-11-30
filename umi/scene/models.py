"""场景、采集批次和任务；此模块不读取清单或设备资产。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict


from umi.config import collection_schema
from umi.config.parameter_models import ReconstructionParameters
from umi.core.arms import ARMS
from umi.store import layout

if TYPE_CHECKING:
    from umi.scene.collection.resolve import SceneOverrides


@dataclass(frozen=True)
class SceneExecutionOptions:
    """umi-scene 单次运行的执行预算与覆盖参数；不写入批次元数据。"""
    jobs: int = 1
    force: bool = False
    cores: str = ''
    dry_run: bool = False
    check_recordings: bool = True
    map_version: str | None = None
    map_epoch: str | None = None
    intrinsics_source: str | None = None
    overrides: SceneOverrides | None = None
    verbose: bool = False


@dataclass(frozen=True)
class Scene:
    # 1. 场景目录、采集资产与生效参数对象
    path: Path
    name: str
    mode: str
    reference_arm: str
    recordings: dict[str, Path]
    rear_calibrations: dict[str, Path]
    parameters: ReconstructionParameters
    devices: dict[str, dict] = field(default_factory=dict)
    recording_serials: dict[str, str] = field(default_factory=dict)
    tag_layout: Path | None = None
    overrides: SceneOverrides | None = None
    batch_root: Path | None = None
    parameter_sources: tuple[str, ...] = ()

    # 2. 后端选择与策略开关
    environment_tags_enabled: bool = False
    reconstruction_mode: str = 'scene_map'
    poster_vio_base_tag_enabled: bool = field(default_factory=collection_schema.poster_vio_base_tag_enabled)
    recording_trim: dict = field(default_factory=dict)
    scene_map_poster_constraint_enabled: bool = False
    scene_map_tag_detection_enabled: bool | None = None
    scene_map_edge_trim: bool = False
    auto_order: tuple[str, ...] = field(default_factory=collection_schema.auto_order)

    # 3. 配置来源追溯
    position_support_gap_sources: dict[str, str] = field(default_factory=dict)
    processing_option_sources: dict[str, str] = field(default_factory=dict)

    @property
    def root(self) -> Path:
        return self.path.parent.parent if self.path.name == 'collection.yaml' else self.path.parent

    @property
    def map_root(self) -> Path:
        return layout.maps(self.batch_root or self.root)

    def role(self, arm: str, lens: str) -> str:
        return 'shared_front' if self.mode == 'shared_front' else ('shared_rear' if lens == 'rear' else f'{arm}_front')

    def localization_lenses(self, arm: str) -> tuple[str, ...]:
        """镜头标定可供其他观测使用；只有这些镜头需要地图定位。"""
        if arm not in ARMS:
            raise ValueError(f'未知手：{arm}')
        if self.mode == 'shared_front':
            return ('front',)
        if self.mode == 'dual':
            return ('front', 'rear')
        raise ValueError(f'未知场景模式：{self.mode}')

    @property
    def environment_tag_detection(self) -> bool:
        """是否运行环境标签检测：collection.yaml 的 poster.detection。"""
        return self.tag_layout is not None and self.environment_tags_enabled

    @property
    def environment_tag_policy(self) -> dict[str, object]:
        """Canonical user-facing policy for environment-tag processing."""
        return {
            'enabled': self.environment_tag_detection,
            'mapping': {
                'enabled': bool(self.parameters.backends.scene_map.poster.tag_mapping_enabled),
                'scale': {'enabled': bool(self.parameters.backends.scene_map.poster.tag_mapping_scale_enabled)},
            },
            'fusion': {'enabled': bool(self.parameters.backends.scene_map.poster.tag_fusion_enabled),
                       'method': self.parameters.backends.scene_map.poster.tag_fusion_method},
        }


@dataclass(frozen=True)
class Session:
    path: Path
    scene: Scene
    map_version: str | None
    map_manifest_sha256: str | None
    kit: dict
    expected_arms: tuple[str, ...]
    mapping: dict = field(default_factory=dict)

    @property
    def root(self) -> Path:
        return layout.owner(self.path)

    @property
    def name(self) -> str:
        return self.root.name

    @property
    def devices(self) -> dict[str, dict]:
        return {item['serial']: {key: value for key, value in item.items() if key != 'serial'}
                for item in self.kit['arms'].values()}

    @property
    def arm_serials(self) -> dict[str, str]:
        return {arm: item['serial'] for arm, item in self.kit['arms'].items()}


@dataclass(frozen=True)
class Episode:
    path: Path
    session: Session
    recordings: dict[str, Path]
    serials: dict[str, str]
    expected_arms: tuple[str, ...]
    recording_refs: dict
    instruction: str
    synchronization: dict
    map_version: str | None = None
    map_selection: dict | None = None

    @property
    def root(self) -> Path:
        return layout.owner(self.path)

    @property
    def scene(self) -> Scene:
        return self.session.scene

    @property
    def output(self) -> Path:
        return self.root / 'results'

    def offsets(self) -> dict[str, float]:
        missing = set(self.expected_arms) - set(self.recordings.keys())
        if missing:
            raise ValueError('录像不完整，缺少：' + ', '.join(sorted(missing)))
        return {arm: self.synchronization['offsets_s'][arm] for arm in self.recordings}


class BuildSceneResult(TypedDict, total=False):
    status: str
    version: str
    frame_id: str
    output: str
    scene: str
    inputs: dict


class EpisodeRunResult(TypedDict, total=False):
    status: str
    output: str
    frame_id: str
    common_interval_s: list[float] | None
    inputs: dict
    synchronization: dict
    quality: dict
    backend: str
    fallback: bool
    elapsed_s: float
