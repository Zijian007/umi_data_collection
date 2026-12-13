"""轨迹处理的相机/法兰外参资产选择。"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING


from umi.devices import calibration_assets, rear_fallback, registry
from umi.devices.gripper_assets import (
    read_base_tag_extrinsic,
    read_flange_camera_geometry,
    read_tag_sizes,
    validate_tag_sizes,
)
from umi.infra.files import write_json
from umi.infra.paths import GRIPPERS_ROOT
from umi.infra.provenance import canonical_hash, file_hash

if TYPE_CHECKING:
    from umi.devices.rear_fallback import FactoryRearCalibration

DEFAULT_FRONT_MASK = GRIPPERS_ROOT / 'masks/front_hand_mask.png'


@dataclass(frozen=True)
class CalibratedCamera:
    serial: str
    selected: SelectedCalibration
    measurements: dict[str, dict]
    files: dict[str, Path]
    tag_distance_measurement: dict | None = None
    factory_rear: FactoryRearCalibration | None = None
    base_tag: dict | None = None

    @cached_property
    def asset_hashes(self) -> dict[str, str]:
        hashes = {name: file_hash(path) for name, path in sorted(self.files.items())}
        if self.tag_distance_measurement is not None and 'tag_distance' not in hashes:
            hashes['tag_distance'] = canonical_hash(self.tag_distance_measurement)
        if self.base_tag is not None:
            identity = {
                key: value for key, value in self.base_tag.items()
                if key not in ('extrinsic', 'T_camera_base_tag_matrix')
            }
            hashes['base_tag'] = canonical_hash(identity)
        if self.factory_rear is not None:
            hashes['rear'] = self.factory_rear.sha256
        return hashes

    def trajectory_identity(self) -> dict:
        """Camera assets that affect localization and trajectory estimation."""
        return dict(
            serial=self.serial,
            assets={name: digest for name, digest in self.asset_hashes.items()
                    if name != 'tag_distance'},
            intrinsics_source=self.selected.intrinsics_source,
            calibration_version=self.selected.calibration_id,
        )


@dataclass(frozen=True)
class CalibrationAssets:
    camera_json: Path
    flange_camera: Path | None
    front_mask: Path

    def hashes(self) -> dict[str, str]:
        return {
            name: file_hash(path)
            for name, path in (
                ("camera_json", self.camera_json), ("flange_camera", self.flange_camera),
                ("front_mask", self.front_mask),
            ) if path is not None
        }


@dataclass(frozen=True)
class SelectedCalibration:
    assets: CalibrationAssets
    directory: Path
    calibration_id: str
    camera_serial: str | None
    source: str
    selection: str
    status: str
    time_offset_ns: int
    geometry: dict | None = None
    intrinsics_source: str = "measured"

    def summary(self) -> dict:
        """Keep the existing calibration_used fields for report consumers."""
        return dict(source=self.source, id=self.calibration_id, dir=str(self.directory),
                    serial=self.camera_serial,
                    status=self.status, selection=self.selection, intrinsics_source=self.intrinsics_source)


def _from_registry(record: dict, assets: CalibrationAssets, *, calibration_id: str,
                   selection: str, status: str) -> SelectedCalibration:
    flange = assets.flange_camera
    serial = record.get('serial')
    return SelectedCalibration(
        assets=assets, directory=Path(record['dir']), calibration_id=calibration_id,
        camera_serial=serial, source=record['source'], selection=selection,
        status=status, time_offset_ns=int(record['cam_time_offset_ns']),
        geometry=(
            read_flange_camera_geometry(
                flange,
                expected_serial=serial,
                expected_lens='front',
                require_identity=(selection == 'scene_registry'),
            )
            if flange is not None else None
        ),
        intrinsics_source=record.get('intrinsics_source', 'measured'),
    )


def rear_files(devices: dict[str, dict]) -> dict[str, Path]:
    return {serial: registry.rear_path(serial, device_binding['rear_calibration'])
            for serial, device_binding in devices.items() if 'rear_calibration' in device_binding}


def require_calibration_source(kit: dict, requested_source: str) -> None:
    """核对固定版本的来源，不把旧批次自动切换到另一套测量。"""
    calibration_assets.validate_intrinsics_source(requested_source)
    for binding in kit['arms'].values():
        camera = registry.get(binding['serial'], calibration=binding['calibration'])
        calibration_assets.require_intrinsics_source(camera, requested_source)
        if binding.get('rear_calibration'):
            calibration_assets.read_rear(registry.rear_path(binding['serial'], binding['rear_calibration']),
                                         serial=binding['serial'], expected_source=requested_source)
        elif binding.get('rear_intrinsics_source') not in (None, requested_source):
            raise ValueError('冻结批次的环境镜头来源与请求不同；请从 collection.yaml 重新选择')


def select_calibrated_camera(recording_path: Path, devices: dict[str, dict], *,
                             rear_calibrations: dict[str, Path] | None = None, include_rear=False,
                             dual=False, require_poster=False,
                             check_forward_kb4: Callable[[], None]) -> CalibratedCamera:
    # 场景路径不接受工程样例/跨设备覆盖；身份始终由原始录像决定。
    serial = registry.read_insv_serial(recording_path)
    if serial not in devices:
        raise ValueError(f'相机 {serial} 未固定到场景/采集套件，请先登记设备配置')
    device_binding = devices[serial]
    device_record = registry.get(serial, calibration=device_binding['calibration'])
    recorded_source = device_record.get('intrinsics_source', 'measured')
    expected_source = device_binding.get('intrinsics_source') or recorded_source
    calibration_assets.require_intrinsics_source(device_record, expected_source, label=f'相机 {serial} 工作镜头')
    if recorded_source == 'factory':

        check_forward_kb4()
        calibration_assets.check_recording(recording_path, device_record['intrinsics_provenance'])
    if not re.fullmatch(r'[A-Za-z0-9_-]+', device_record['serial']):
        raise ValueError('相机序列号包含非法路径字符')
    if device_record['status'] != 'active' or device_record.get('calibration_owner', serial) != serial:
        raise ValueError('共享场景需要本设备已登记的完整相机标定，不能使用 sample')
    gripper = device_binding.get('gripper', {})
    if 'flange_camera' in gripper:
        flange_path = Path(gripper['flange_camera'])
    elif device_binding.get('flange_camera_calibration'):
        flange_path = registry.flange_camera_path(serial, device_binding['flange_camera_calibration'])
    else:
        flange_path = None
    assets = CalibrationAssets(Path(device_record['json']), flange_path,
                                        Path(gripper['mask']) if 'mask' in gripper else DEFAULT_FRONT_MASK)
    calibration_selection = _from_registry(device_record, assets, calibration_id=device_binding['calibration'],
                                           selection='scene_registry', status=device_record['status'])
    asset_paths = dict(front=assets.camera_json, mask=assets.front_mask)
    if flange_path is not None:
        asset_paths['flange_camera'] = flange_path
    tag_distance_measurement = None
    if 'tag_distance' in gripper:
        raw_tag_distance = gripper['tag_distance']
        if isinstance(raw_tag_distance, dict):
            tag_distance_measurement = validate_tag_sizes(raw_tag_distance)
        else:
            asset_paths['tag_distance'] = Path(raw_tag_distance)
            tag_distance_measurement = read_tag_sizes(asset_paths['tag_distance'])
    base_tag = dict(gripper['base_tag']) if isinstance(gripper.get('base_tag'), dict) else gripper.get('base_tag')
    if isinstance(base_tag, dict):
        extrinsic_path = None
        if base_tag.get('extrinsic'):
            extrinsic_path = Path(base_tag['extrinsic'])
        elif device_binding.get('base_tag_calibration'):
            extrinsic_path = registry.base_tag_path(serial, device_binding['base_tag_calibration'])
        if extrinsic_path is not None:
            extrinsic_doc = read_base_tag_extrinsic(extrinsic_path)
            if 'tag_id' in extrinsic_doc and extrinsic_doc['tag_id'] != base_tag.get('id'):
                raise ValueError(
                    f"base_tag 外参文件 tag_id={extrinsic_doc['tag_id']} 与 kit 配置 id={base_tag.get('id')} 不一致"
                )
            if (
                'tag_size_mm' in extrinsic_doc
                and 'size_mm' in base_tag
                and abs(float(extrinsic_doc['tag_size_mm']) - float(base_tag['size_mm'])) > 0.05
            ):
                raise ValueError(
                    f"base_tag 外参文件 tag_size_mm={extrinsic_doc['tag_size_mm']} 与 kit 配置 size_mm={base_tag['size_mm']} 不一致"
                )
            if 'camera_serial' in extrinsic_doc and extrinsic_doc['camera_serial'] != serial:
                raise ValueError(
                    f"base_tag 外参文件 camera_serial={extrinsic_doc['camera_serial']} 与相机 {serial} 不一致"
                )
            asset_paths['base_tag_extrinsic'] = extrinsic_path
            base_tag['T_camera_base_tag_matrix'] = extrinsic_doc['T_camera_base_tag_matrix']
    lens_calibrations = dict(front=dict(device_record['measurement'], intrinsics_source=recorded_source))
    manifest = Path(device_record['dir'])/'manifest.json'
    if manifest.is_file(): asset_paths['front_manifest'] = manifest
    factory_rear = None
    rear_calibrations = rear_calibrations or {}
    if dual or include_rear or serial in rear_calibrations:
        rear_calibration_path = rear_calibrations.get(device_record['serial'])
        rear_source = device_binding.get('rear_intrinsics_source', expected_source)
        if rear_calibration_path is None:
            if device_binding.get('rear_intrinsics_source') == 'measured':
                raise ValueError('所选 rear measured 标定缺失；请登记环境镜头实测参数')
            factory_rear = rear_fallback.derive(recording_path, front_path=assets.camera_json,
                                               serial=serial, front_source=expected_source)
            measured = factory_rear.measurement
        else:
            measured, _ = calibration_assets.read_rear(rear_calibration_path, serial=serial,
                expected_source=rear_source, video=recording_path)
            asset_paths['rear'] = rear_calibration_path
        if measured['intrinsics_source'] == 'factory' and dual:

            check_forward_kb4()
        lens_calibrations['rear'] = measured
    if require_poster and 'rear' not in lens_calibrations:
        raise ValueError('启用环境海报融合需要海报布局与本设备可用的环境镜头参数')
    return CalibratedCamera(device_record['serial'], calibration_selection, lens_calibrations, asset_paths,
                            tag_distance_measurement=tag_distance_measurement, factory_rear=factory_rear, base_tag=base_tag)


def snapshot_cameras(cameras: dict[str, CalibratedCamera], directory: Path,
                     *, only: tuple[str, ...] | None = None, share_identical: bool = False) -> dict[str, CalibratedCamera]:
    """每次运行只复制一次小型资产，计算与结果均引用这份独立副本；only 限定需要冻结的资产。"""
    snapshots = {}
    shared = {}
    for arm, camera in cameras.items():
        expected_tag_hash = camera.asset_hashes.get('tag_distance')
        files = {}
        for name, source in camera.files.items():
            if only is not None and name not in only:
                continue
            target = directory / 'devices' / camera.serial / (name + source.suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)
            if share_identical and name in ('mask', 'flange_camera', 'tag_distance', 'base_tag_extrinsic'):
                key = (name, file_hash(source))
                frozen = shared.get(key)
                if frozen is None:
                    shutil.copyfile(source, target)
                    shared[name, file_hash(target)] = target
                else:
                    try:
                        os.link(frozen, target)
                    except OSError:
                        shutil.copyfile(frozen, target)
            else:
                shutil.copyfile(source, target)
            files[name] = target
        if camera.factory_rear is not None:
            files['rear'] = directory / 'devices' / camera.serial / 'rear.json'
            camera.factory_rear.freeze(files['rear'])
        if (
            'tag_distance' not in files
            and camera.tag_distance_measurement is not None
            and (only is None or 'tag_distance' in only)
        ):
            target = directory / 'devices' / camera.serial / 'tag_distance.json'
            write_json(target, camera.tag_distance_measurement)
            files['tag_distance'] = target
        if 'tag_distance' in files:
            if (
                ('tag_distance' in camera.files and file_hash(files['tag_distance']) != expected_tag_hash)
                or read_tag_sizes(files['tag_distance']) != camera.tag_distance_measurement
            ):
                raise ValueError('标签尺寸在读取与冻结之间发生变化，请重新运行')
        assets = CalibrationAssets(files['front'], files.get('flange_camera'), files['mask'])
        base_tag = camera.base_tag
        if isinstance(base_tag, dict) and 'base_tag_extrinsic' in files:
            base_tag = dict(base_tag, extrinsic=str(files['base_tag_extrinsic']))
        snapshots[arm] = replace(
            camera,
            selected=replace(camera.selected, assets=assets),
            files=files,
            factory_rear=None,
            base_tag=base_tag,
        )
    return snapshots
