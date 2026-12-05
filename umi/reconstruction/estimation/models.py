"""请求、输出路径和阶段结果；不在数据结构中启动处理或创建目录。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from umi.config.parameter_models import ReconstructionParameters
from umi.perception.orb.slam import OrbContext, OrbEngine
from umi.perception.video.lens import LensSettings
from umi.perception.video.recording import RecordingPaths as VideoRecordingPaths

if TYPE_CHECKING:
    from umi.reconstruction.estimation.fusion.models import FusionOutput


@dataclass(frozen=True)
class OrbRecordingPaths(VideoRecordingPaths):
    @property
    def reconstruction(self) -> Path:
        return self.debug / 'reconstruction'

    def attempt(self, number: int) -> Path:
        return self.reconstruction / f'try_{number}'


@dataclass(frozen=True)
class ReconstructionSettings:
    """独立轨迹额外使用的离线融合设置。"""

    lens: LensSettings
    engine: OrbEngine
    time_offset_ns: str
    camera_json: Path
    parameters_file: Path
    poster_manifest: Path | None = None
    rear_q_ic: tuple[float, ...] | None = None
    rear_lever: tuple[float, ...] | None = None


@dataclass(frozen=True)
class ReconstructionContext:
    """Resolved engine inputs for scene fallback and calibration trajectory validation."""

    paths: OrbRecordingPaths
    settings: ReconstructionSettings
    parameters: ReconstructionParameters
    frame_count: int
    cores: str = ''
    tag_fusion_enabled: bool = False
    maximum_position_support_gap_s: float | None = None
    correct_poster_clock: bool = False
    confirm_zupt_visually: bool = False

    def orb_context(self) -> OrbContext:
        lens = self.settings.lens
        return OrbContext(self.settings.engine, lens.environment, self.parameters.shared.orb, self.frame_count, self.cores)


@dataclass(frozen=True)
class FusionArtifacts:
    trajectory: Path
    quality_report: Path
    result: FusionOutput
    input_identity: str | None = None


@dataclass(frozen=True)
class AttemptResult:
    attempts: list[dict]
    chosen: int | None
    directory: Path | None
    reason: str | None = None
    failed_stage: str | None = None
    quality_rejected: bool = False
    fusion: FusionArtifacts | None = None
