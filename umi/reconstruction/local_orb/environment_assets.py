"""准备和校验本地 ORB 重建所需的环境海报资产，供场景后端调用。"""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from umi.config.parameter_models import SharedPosterParameters
from umi.devices.calibration_assets import read_basalt
from umi.infra import provenance
from umi.infra.files import write_json
from umi.perception.poster import detection as environment_tags
from umi.perception.poster import layout as tag_board

if TYPE_CHECKING:
    from umi.reconstruction.estimation.fusion.poster import FusionPosterInputs


@dataclass(frozen=True)
class PosterAssetHashes:
    layout_sha256: str
    rear_sha256: str


def prepare_poster(
    video: Path,
    directory: Path,
    layout: Path,
    rear: Path,
    parameters: SharedPosterParameters,
    *,
    expected: PosterAssetHashes | None = None,
    progress: Callable[[str], None] | None = None,
    detection_cache: Path | None = None,
    detection_snapshot: environment_tags.DetectionSnapshot | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    frozen_layout, frozen_rear = directory / 'layout.json', directory / 'rear.json'
    shutil.copyfile(layout, frozen_layout)
    shutil.copyfile(rear, frozen_rear)
    board = tag_board.load(frozen_layout)
    if expected is not None and (
        board.asset_hash != expected.layout_sha256 or provenance.file_hash(frozen_rear) != expected.rear_sha256
    ):
        raise ValueError('海报布局或 rear 标定在预检后发生变化')
    detection_settings = environment_tags.DetectionSettings(
        border_bits=board.border_bits,
        ids=board.ids,
        dictionary=board.dictionary,
        minimum_side_px=parameters.detection.minimum_side_px,
        max_radius_half_px=parameters.detection.max_radius_half_px,
        minimum_decision_margin=0.0,
    )
    cache_directory = detection_cache if detection_cache is not None else directory / 'detection'
    if detection_snapshot is None:
        detection_report = environment_tags.cached(
            video, cache_directory, detection_settings, layout=board, progress=progress
        )
    else:
        if detection_snapshot.layout.asset_hash != board.asset_hash:
            raise ValueError('预备海报标签的布局与冻结布局不一致')
        cache_directory = detection_snapshot.directory
        detection_report = detection_snapshot.report
    if cache_directory.resolve() != (directory / 'detection').resolve():
        (directory / 'detection').mkdir(exist_ok=True)
        for name in ('observations.npz', 'detection.json', 'report.json'):
            shutil.copyfile(cache_directory / name, directory / 'detection' / name)
    manifest_path = directory / 'input.json'
    write_json(
        manifest_path,
        dict(
            schema_version=1,
            layout='layout.json',
            rear='rear.json',
            observations='detection/observations.npz',
            assets={
                name: provenance.file_hash(directory / name)
                for name in ('layout.json', 'rear.json', 'detection/observations.npz')
            },
            parameters=asdict(parameters),
            detection_identity=detection_report['identity_hash'],
        ),
    )
    return manifest_path


def load_poster(manifest_path: Path) -> FusionPosterInputs:
    from umi.reconstruction.estimation.fusion.poster import FusionPosterInputs

    manifest = json.loads(manifest_path.read_text())
    if manifest['schema_version'] != 1:
        raise ValueError('未知海报输入版本')
    snapshot_directory = manifest_path.parent.resolve()
    for asset_name, expected_hash in manifest['assets'].items():
        asset_path = (snapshot_directory / asset_name).resolve()
        if not asset_path.is_relative_to(snapshot_directory) or provenance.file_hash(asset_path) != expected_hash:
            raise ValueError('冻结海报输入哈希不匹配')
    for asset_kind in ('layout', 'rear', 'observations'):
        if manifest[asset_kind] not in manifest['assets']:
            raise ValueError('海报输入未被哈希覆盖')
    observations = environment_tags.load_observations(snapshot_directory / manifest['observations'])
    return FusionPosterInputs(
        tag_board.load(snapshot_directory / manifest['layout']),
        observations,
        read_basalt(snapshot_directory / manifest['rear']),
    )
