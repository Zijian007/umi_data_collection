"""原片时间戳、IMU 与数据集路径。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from umi.core.frame import STEP
from umi.devices.x3 import extraction


@dataclass(frozen=True)
class RecordingPaths:
    output: Path

    @property
    def debug(self) -> Path:
        return self.output / "debug"

    @property
    def logs(self) -> Path:
        return self.debug / "logs"

    @property
    def dataset(self) -> Path:
        return self.debug / "dataset"

    @property
    def lens_videos(self) -> Path:
        return self.debug / "lens_videos"


@dataclass(frozen=True)
class RecordingData:
    manifest: dict
    imu_csv: Path
    times_csv: Path | None = None


def prepare(video: Path, paths: RecordingPaths, *, allow_irregular: bool = False, frame_step: int = STEP) -> RecordingData:
    manifest = extraction.extract(video, paths.dataset, frame_step=frame_step)
    imu_csv = paths.dataset / 'mav0/imu0/data.csv'
    frames = manifest["frames"]
    if frames["regular"]:
        return RecordingData(manifest, imu_csv)
    if not allow_irregular:
        raise extraction.Refused(
            "帧时间不规则（最大偏差 %.1f ms，%d 处间隔异常）；默认拒绝处理。"
            "如需继续，可加 --allow-irregular（该处理路径尚未验证）"
            % (frames["max_deviation_from_grid_ms"], frames["gaps_over_1p5x_median"]))
    times_csv = paths.debug / "times.csv"
    write_times_csv(paths.dataset / "mav0", times_csv)
    return RecordingData(manifest, imu_csv, times_csv)


def write_times_csv(mav0: Path, path: Path) -> None:
    rows = [line.split(",")[0] for line in (mav0 / "cam0" / "data.csv").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")]
    path.write_text("t_canonical_s\n" + "".join("%.9f\n" % (int(row) / 1e9) for row in rows), encoding="utf-8")
