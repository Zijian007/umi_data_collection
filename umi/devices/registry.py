"""Camera registry: current measured calibrations; assembly geometry belongs to kits.

The trajectory engine looks up the serial in the recording's INSV trailer. Missing serial, missing record,
or hash mismatch is reported as an explicit device error.
``UMI_TRAJ_CALIB`` explicitly selects calibration assets for an engine invocation, including
candidate validation by ``umi-calib``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from umi.devices import calibration_assets, gripper_assets
from umi.infra import provenance as artifact_identity
from umi.infra.files import locked, write_json
from umi.infra.paths import REGISTRY_ROOT

ROOT = REGISTRY_ROOT
INDEX = ROOT / "index.json"
CAMERAS = ROOT / "cameras"


class RegistryError(RuntimeError):
    """The recording cannot be matched to a device record. Message is shown to the user."""


class UnknownCameraError(RegistryError):
    """The serial has no registry entry; other registry failures must not fall back."""


def validate_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise RegistryError(f"设备或版本 ID 无效：{value!r}")
    return value


def load_index() -> dict:
    """索引只保存选择；目录身份在读取时展开。"""
    if not INDEX.is_file():
        raise RegistryError(f"设备档案索引不存在：{INDEX}")
    idx = json.loads(INDEX.read_text(encoding="utf-8"))
    if idx.get("kind") != "umi_device_registry" or idx.get("version") != 3:
        raise RegistryError(f"设备档案需要 version: 3：{INDEX}")
    for serial, record in idx['devices'].items():
        validate_id(serial)
        if record.get('serial', serial) != serial:
            raise RegistryError(f'设备键名与序列号不一致：{serial}')
        record['serial'] = serial
        for field in ('calibration_sources', 'rear_calibration_sources'):
            variants = record.get(field, {})
            if not isinstance(variants, dict) or variants.keys()-{'measured', 'factory'}:
                raise RegistryError(f'设备的 {field} 必须为 measured/factory 当前参数映射')
            for version in variants.values(): validate_id(version)
    return idx


def save_index(idx: dict) -> None:
    """不落盘重复的序列号或已有标定档案中的来源备注。"""
    devices = {}
    for serial, record in idx['devices'].items():
        if record.get('serial', serial) != serial:
            raise RegistryError(f'设备键名与序列号不一致：{serial}')
        devices[serial] = {key: value for key, value in record.items()
                           if key not in ('serial', 'note')}
    write_json(INDEX, dict(idx, devices=devices))


def version_assets(directory: Path) -> dict:
    """读取当前版本目录并核对完整资产哈希。"""
    manifest = json.loads((directory / 'manifest.json').read_text())
    if 'version' in manifest and manifest.get('version') != directory.name:
        raise RegistryError(f'版本目录与清单身份不一致：{directory}')
    if not isinstance(manifest.get('assets'), dict) or not manifest['assets']:
        raise RegistryError(f'资产清单为空：{directory}')
    for name, digest in manifest['assets'].items():
        target = (directory / name).resolve()
        if not target.is_relative_to(directory.resolve()) or not target.is_file() or artifact_identity.file_hash(target) != digest:
            raise RegistryError(f'资产缺失或哈希不一致：{directory / name}')
    return manifest


def _now_iso() -> str:
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


_MUTABLE_MANIFEST_KEYS = frozenset({'note', 'installed_at', 'summary'})


def store_version(parent: Path, version: str, files: dict[str, Path], **metadata) -> Path:
    """先在临时目录完整复制，再发布新版本；已有版本永不覆盖。"""
    directory = parent / validate_id(version)
    wanted = {name: artifact_identity.file_hash(source) for name, source in files.items()}
    if directory.exists():
        existing = version_assets(directory)
        if any(existing.get(key) != value for key, value in metadata.items() if key not in _MUTABLE_MANIFEST_KEYS):
            raise RegistryError(f'已有版本身份不匹配：{directory}')
        if any(existing['assets'].get(name) != digest for name, digest in wanted.items()):
            raise RegistryError(f'同名版本内容不同，拒绝覆盖：{directory}')
        return directory
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix='.install-', dir=parent))
    try:
        for name, source in files.items():
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        if any(artifact_identity.file_hash(temporary / name) != digest for name, digest in wanted.items()):
            raise RegistryError('安装期间源资产发生变化，拒绝发布')
        payload = {key: value for key, value in metadata.items() if value is not None}
        payload.setdefault('installed_at', _now_iso())
        write_json(temporary / 'manifest.json', dict(version=version, assets=wanted, **payload))
        temporary.rename(directory)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return directory


def _current_key(source: str) -> str:
    """来源名只用于选择指针，不能充当不可变版本身份。"""
    return calibration_assets.validate_intrinsics_source(source)


def _version_id(*, serial: str, lens: str, source: str, files: dict[str, Path]) -> str:
    """Derive a stable immutable identity from the complete installed payload."""
    wanted = {name: artifact_identity.file_hash(path) for name, path in sorted(files.items())}
    digest = artifact_identity.canonical_hash(dict(serial=serial, lens=lens,
                                                   intrinsics_source=source, assets=wanted))
    return f'{lens}_{source}_{digest[:16]}'


def _version_directory(serial: str, lens: str, source: str, version: str) -> Path:
    return (CAMERAS / validate_id(serial) / 'calibrations' / lens / _current_key(source)
            / validate_id(version))


def iter_version_directories(serial: str, lens: str):
    root = CAMERAS / validate_id(serial) / 'calibrations' / lens
    for source in ('measured', 'factory'):
        parent = root / source
        if not parent.is_dir():
            continue
        for directory in sorted(parent.iterdir()):
            if directory.is_dir():
                yield source, directory


def _named_asset_version_directory(serial: str, category: str, version: str) -> Path:
    return CAMERAS / validate_id(serial) / 'calibrations' / category / validate_id(version)


def _iter_named_asset_directories(serial: str, category: str):
    root = CAMERAS / validate_id(serial) / 'calibrations' / category
    if not root.is_dir():
        return
    for directory in sorted(root.iterdir()):
        if directory.is_dir() and not directory.name.startswith('.'):
            yield directory


def _named_asset_path(
    serial: str,
    category: str,
    version: str,
    *,
    kind: str,
    filename: str,
    label: str,
) -> Path:
    directory = _named_asset_version_directory(serial, category, version)
    if not directory.is_dir():
        raise RegistryError(f'{label} 标定不可变版本不存在：{serial}/{category}/{version}')
    try:
        metadata = version_assets(directory)
    except OSError as error:
        raise RegistryError(f'{label} 标定不存在或已损坏：{directory}') from error
    if metadata.get('kind') != kind or metadata.get('serial') != serial:
        raise RegistryError(f'{label} 标定版本身份不匹配')
    if filename not in metadata['assets']:
        raise RegistryError(f'{label} 外参文件未纳入资产哈希清单')
    return directory / filename


def iter_base_tag_version_directories(serial: str):
    return _iter_named_asset_directories(serial, 'base_tag')


def iter_flange_camera_version_directories(serial: str):
    return _iter_named_asset_directories(serial, 'flange_camera')


def find_version(serial: str, lens: str, identity: str) -> Path:
    """Resolve an immutable version ID; source names resolve through current pointers."""
    identity = validate_id(identity)
    try:
        record = load_index()['devices'].get(validate_id(serial), {})
    except RegistryError:
        record = {}
    field = {'front': 'calibration_sources', 'rear': 'rear_calibration_sources'}.get(lens)
    current = record.get(field, {})
    identity = current.get(identity, identity)
    for _, directory in iter_version_directories(serial, lens):
        if directory.name == identity:
            return directory
    # Independent trajectory rear assets are installed directly under the
    # device calibration root and are not selected through source pointers.
    direct = CAMERAS / validate_id(serial) / 'calibrations' / identity
    if direct.is_dir():
        return direct
    raise RegistryError(f'标定不可变版本不存在：{serial}/{lens}/{identity}')


def bundle_sha256(bundle_dir: Path) -> str:
    return artifact_identity.file_hash(calibration_assets.calibration_path(Path(bundle_dir)))


def read_insv_identity(path: Path) -> dict:
    """Serial / firmware from the INSV trailer. Does not decode video or IMU samples."""
    from umi.devices.x3.insv_reader import metadata_summary, parse_trailer, read_metadata

    path = Path(path)
    tr = parse_trailer(path)
    if not tr.get("present"):
        raise RegistryError(f"{path.name} 缺少 Insta360 尾部数据；请使用原始 .insv，不能使用 Studio 导出视频")
    meta = metadata_summary(read_metadata(path, tr))
    serial = meta.get("serial")
    if not serial:
        raise RegistryError(f"{path.name} 的尾部数据缺少相机序列号")
    return {"serial": str(serial), "firmware": meta.get("firmware"), "model": meta.get("model")}


def read_insv_serial(path: Path) -> str:
    return read_insv_identity(path)["serial"]


def default_front_version(record: dict) -> str | None:
    sources = record.get('calibration_sources', {})
    return sources.get('measured') or sources.get('factory')


def _record_view(serial: str, device_record: dict, *, calibration: str | None = None) -> dict:
    if device_record.get('status') != 'active':
        raise RegistryError(f'相机 {serial} 的档案状态无效')
    sources = device_record.get('calibration_sources', {})
    requested = calibration or default_front_version(device_record)
    if not requested:
        raise RegistryError(f'相机 {serial} 尚未登记工作镜头（front）标定；请标定 front 后执行 ./umi-calib.sh install')
    validate_id(requested)
    source_hint = requested if requested in sources else None
    version = sources.get(requested, requested)
    # 设备测量来源必须明确；场景模式拒绝跨设备借用标定。
    owner = device_record.get('calibration_owner', serial)
    calibration_description = read_front_version(owner, version)
    calibration_description.update(serial=serial, status=device_record['status'])
    if source_hint is not None:
        calibration_source = source_hint
        calibration_description['intrinsics_source'] = calibration_source
    return calibration_description


def read_front_version(serial: str, version: str) -> dict:
    """读取设备自身 front 的不可变版本。"""
    directory = find_version(serial, 'front', version)
    try:
        version_manifest = version_assets(directory)
    except OSError as error:
        raise RegistryError(f'相机当前标定不存在或已被新安装替代：{directory}') from error
    if version_manifest.get('kind') != 'umi_camera_calibration' or version_manifest.get('serial') != serial:
        raise RegistryError(f'相机当前标定身份不一致：{directory}')
    bundle = directory / 'bundle'
    calibration_description = calibration_assets.describe(bundle, 'registry')
    metadata_name = 'manifest.json' if calibration_description['bundle_schema_version'] == 3 else 'bundle.json'
    required = {'bundle/' + metadata_name, 'bundle/' + calibration_assets.calibration_path(bundle).name}
    if not required <= version_manifest['assets'].keys():
        raise RegistryError('工作镜头测量或清单未纳入资产哈希清单')
    metadata = json.loads((bundle / metadata_name).read_text())
    if calibration_description['bundle_schema_version'] == 3 and (metadata.get('camera_serial') != serial or metadata.get('lens') != 'front'):
        raise RegistryError('工作镜头测量的设备或镜头身份不匹配')
    calibration_description.update(
        source='registry', serial=serial, note=version_manifest.get('note'),
        calibration_version=version, calibration_owner=serial,
        bundle_sha256=bundle_sha256(bundle),
    )
    return calibration_description


def get(serial: str, *, calibration: str | None = None,
        intrinsics_source: str | None = None) -> dict:
    index_data = load_index()
    device_record = index_data['devices'].get(serial)
    if device_record is None:
        raise UnknownCameraError(f'相机 {serial!r} 尚未登记；标定验收后执行 ./umi-calib.sh install。')
    if intrinsics_source is not None:
        calibration_assets.validate_intrinsics_source(intrinsics_source)
        if calibration is None:
            calibration = device_record.get('calibration_sources', {}).get(intrinsics_source)
            if calibration is None:
                raise ValueError(f'相机 {serial} 缺少 {intrinsics_source} 来源的工作镜头标定')
    selected = _record_view(serial, device_record, calibration=calibration)
    calibration_assets.require_intrinsics_source(selected, intrinsics_source, label=f'相机 {serial} 标定')
    return selected


def pin(serial: str, *, intrinsics_source: str | None = None) -> dict:
    record = get(serial, intrinsics_source=intrinsics_source)
    if record['status'] != 'active' or record['calibration_owner'] != serial:
        raise RegistryError(f'场景采集需要 {serial} 自身的已启用实测标定')
    binding = dict(calibration=record['calibration_version'],
                   intrinsics_source=record['intrinsics_source'])
    return binding


def _prepare_rear_registration(source: Path, *, note: str | None = None, summary: dict | None = None) -> dict:
    rear_calibration_record = json.loads(source.read_text())
    serial = validate_id(rear_calibration_record.get('camera_serial'))
    try:
        measurement, _ = calibration_assets.read_rear(source, serial=serial)
    except ValueError as error:
        raise RegistryError(str(error)) from error
    key = _current_key(measurement['intrinsics_source'])
    files = {'rear_calibration.json': source}
    version = _version_id(serial=serial, lens='rear', source=key, files=files)
    return dict(
        serial=serial,
        key=key,
        version=version,
        files=files,
        parent=_version_directory(serial, 'rear', key, version).parent,
        note=note,
        summary=summary,
    )


def register_rear(source: Path, *, note: str | None = None, summary: dict | None = None) -> dict:
    return register_transaction(rear=dict(source=source, note=note, summary=summary))['rear']


def current_rear_version(serial: str, source: str) -> str | None:
    """只读当前选择；缺少选择与选择损坏分开处理，后者不能自动兜底。"""
    calibration_assets.validate_intrinsics_source(source)
    record = load_index()['devices'].get(validate_id(serial))
    if record is None:
        raise UnknownCameraError(f'相机 {serial} 尚未登记')
    version = record.get('rear_calibration_sources', {}).get(source)
    if version is not None:
        calibration_assets.read_rear(rear_path(serial, version), serial=serial, expected_source=source)
    return version


def current_camera(serial: str, *, front: str, rear: str) -> dict:
    """将用户的两个来源选择解析为本次运行固定的参数身份。"""
    camera = get(serial, intrinsics_source=front)
    if camera['status'] != 'active' or camera['calibration_owner'] != serial:
        raise RegistryError(f'新采集需要 {serial} 自身的已启用标定')
    binding = dict(serial=serial, calibration=camera['calibration_version'],
                   intrinsics_source=front, rear_intrinsics_source=rear)
    rear_version = current_rear_version(serial, rear)
    if rear_version is not None:
        binding['rear_calibration'] = rear_version
    elif rear == 'measured':
        raise RegistryError(f'相机 {serial} 缺少当前 rear measured 标定；请标定并执行 install，或选择 rear: factory')
    return binding


def rear_path(serial: str, version: str) -> Path:
    directory = find_version(serial, 'rear', version)
    try:
        metadata = version_assets(directory)
    except OSError as error:
        raise RegistryError(f'环境镜头当前标定不存在或已被新安装替代：{directory}') from error
    if metadata.get('kind') != 'umi_rear_calibration' or metadata.get('serial') != serial:
        raise RegistryError('环境镜头标定版本身份不匹配')
    if 'rear_calibration.json' not in metadata['assets']:
        raise RegistryError('环境镜头测量未纳入资产哈希清单')
    return directory / 'rear_calibration.json'


def _prepare_base_tag_registration(
    source: Path,
    *,
    camera_serial: str | None = None,
    note: str | None = None,
    summary: dict | None = None,
    require_existing_device: bool = True,
) -> dict:
    source = Path(source).expanduser().resolve()
    try:
        document = gripper_assets.read_base_tag_extrinsic(source)
    except (OSError, ValueError) as error:
        raise RegistryError(f'无法读取 base_tag 外参文件：{error}') from error
    file_serial = document.get('camera_serial')
    serial = validate_id((camera_serial or file_serial or '').strip())
    if file_serial and file_serial != serial:
        raise RegistryError(f'base_tag 外参相机序列号 {file_serial} 与目标 {serial} 不一致')
    if require_existing_device:
        get(serial)
    tag_id = document.get('tag_id')
    tag_size_mm = document.get('tag_size_mm')
    files = {'base_tag_extrinsic.json': source}
    digest = artifact_identity.canonical_hash(dict(
        serial=serial,
        kind='umi_base_tag_camera_extrinsic',
        assets={'base_tag_extrinsic.json': artifact_identity.file_hash(source)},
    ))
    tag_part = f'id{tag_id}' if tag_id is not None else 'tag'
    version = f'base_tag_{tag_part}_{digest[:16]}'
    if summary is None:
        metrics = document.get('provenance') or document.get('validation') or {}
        if isinstance(metrics, dict):
            summary = {
                key: metrics[key]
                for key in ('reprojection_rms_px', 'inlier_frames')
                if key in metrics
            } or None
    return dict(
        serial=serial,
        version=version,
        tag_id=tag_id,
        tag_size_mm=tag_size_mm,
        files=files,
        parent=_named_asset_version_directory(serial, 'base_tag', version).parent,
        note=note,
        summary=summary,
    )


def register_base_tag(
    source: Path,
    *,
    camera_serial: str | None = None,
    note: str | None = None,
    summary: dict | None = None,
) -> dict:
    """登记夹爪基座标签相对工作镜头的离线标定外参（不可变版本 + 当前指针）。"""
    return register_transaction(
        base_tag=dict(source=source, camera_serial=camera_serial, note=note, summary=summary)
    )['base_tag']


def base_tag_path(serial: str, version: str) -> Path:
    return _named_asset_path(
        serial, 'base_tag', version,
        kind='umi_base_tag_camera_extrinsic', filename='base_tag_extrinsic.json', label='base_tag',
    )


def current_base_tag_version(serial: str) -> str | None:
    record = load_index()['devices'].get(validate_id(serial))
    if record is None:
        raise UnknownCameraError(f'相机 {serial} 尚未登记')
    version = record.get('base_tag_calibration')
    if version is not None:
        gripper_assets.read_base_tag_extrinsic(base_tag_path(serial, version))
    return version


def register_flange_camera(
    source: Path,
    *,
    camera_serial: str | None = None,
    arm: str | None = None,
    note: str | None = None,
    summary: dict | None = None,
) -> dict:
    """将手眼标定产出的相机光心 ↔ 机械臂末端法兰外参登记到设备档案（不可变版本）。"""
    source = Path(source).expanduser().resolve()
    try:
        document = gripper_assets.read_flange_camera_geometry(source)
    except (OSError, ValueError) as error:
        raise RegistryError(f'无法读取 flange_camera 外参文件：{error}') from error
    if document.get('verdict') == 'FAIL':
        raise RegistryError('flange_camera 手眼标定结论为 FAIL，未通过验收，不能安装')
    file_serial = document.get('camera_serial')
    serial = validate_id((camera_serial or file_serial or '').strip())
    if file_serial and file_serial != serial:
        raise RegistryError(f'flange_camera 外参相机序列号 {file_serial} 与目标 {serial} 不一致')
    get(serial)
    file_arm = document.get('arm')
    resolved_arm = (arm or file_arm or '').strip() or None
    if resolved_arm is not None and resolved_arm not in ('left', 'right'):
        raise RegistryError(f'flange_camera 外参手别无效：{resolved_arm!r}（仅支持 left / right）')
    if file_arm and resolved_arm and file_arm != resolved_arm:
        raise RegistryError(f'flange_camera 外参手别 {file_arm} 与目标 {resolved_arm} 不一致')
    flange_link = document.get('flange_link')
    files = {'flange_camera.json': source}
    digest = artifact_identity.canonical_hash(dict(
        serial=serial,
        kind='umi_flange_camera_extrinsic',
        assets={'flange_camera.json': artifact_identity.file_hash(source)},
    ))
    serial_suffix = serial[-4:]
    version = f'flange_camera_{serial_suffix}_{digest[:16]}'
    if summary is None:
        metrics = document.get('calibration_summary') or document.get('metrics')
        if isinstance(metrics, dict):
            summary = {
                key: metrics[key]
                for key in (
                    'used_poses',
                    'reproj_rmse_px',
                    'loop_board_trans_rms_mm',
                    'loop_board_rot_rms_deg',
                    'cv_param_shift_mm',
                    'cv_param_shift_deg',
                )
                if key in metrics
            } or None
    with locked(ROOT, '.registry.lock'):
        store_version(
            _named_asset_version_directory(serial, 'flange_camera', version).parent,
            version,
            files,
            kind='umi_flange_camera_extrinsic',
            serial=serial,
            arm=resolved_arm,
            flange_link=flange_link,
            note=note,
            summary=summary,
        )
        index = load_index()
        record = index['devices'][serial]
        record['flange_camera_calibration'] = version
        save_index(index)
    return dict(serial=serial, version=version, arm=resolved_arm, flange_link=flange_link)


def flange_camera_path(serial: str, version: str) -> Path:
    return _named_asset_path(
        serial, 'flange_camera', version,
        kind='umi_flange_camera_extrinsic', filename='flange_camera.json', label='flange_camera',
    )


def current_flange_camera_version(serial: str) -> str | None:
    record = load_index()['devices'].get(validate_id(serial))
    if record is None:
        raise UnknownCameraError(f'相机 {serial} 尚未登记')
    version = record.get('flange_camera_calibration')
    if version is not None:
        gripper_assets.read_flange_camera_geometry(flange_camera_path(serial, version))
    return version


def resolve_insv(path: Path, device: str | None = None, *, intrinsics_source: str | None = None) -> dict:
    """Pick the camera calibration for one recording.

    ``device`` overrides the trailer serial (engineer). ``UMI_TRAJ_CALIB`` skips the registry and
    uses that camera bundle.
    """
    if intrinsics_source is not None:
        calibration_assets.validate_intrinsics_source(intrinsics_source)
    env = (os.environ.get("UMI_TRAJ_CALIB") or "").strip()
    if env:
        cal = calibration_assets.describe(Path(env).expanduser().resolve(), 'registry')
        calibration_assets.require_intrinsics_source(cal, intrinsics_source)
        try:
            ident = read_insv_identity(path)
        except RegistryError:
            ident = None
        cal["serial"] = device or (ident["serial"] if ident else None)
        cal["selection"] = "UMI_TRAJ_CALIB"
        return cal
    serial = device or read_insv_serial(path)
    cal = get(serial, intrinsics_source=intrinsics_source) if intrinsics_source else get(serial)
    cal["selection"] = "registry"
    return cal


def _prepare_front_registration(
    serial: str,
    bundle_dir: Path,
    *,
    status: str = "active",
    note: str | None = None,
    summary: dict | None = None,
) -> dict:
    serial = validate_id(serial.strip())
    if status != 'active':
        raise RegistryError('登记设备的状态必须为 active')
    description = calibration_assets.describe(bundle_dir, 'registry')
    if description['bundle_schema_version'] == 3:
        metadata = json.loads((bundle_dir / 'manifest.json').read_text())
        if metadata['camera_serial'] != serial or metadata['lens'] != 'front':
            raise RegistryError('标定清单的相机序列号或镜头与登记目标不一致')
    names = ('calibration.json', 'manifest.json') if (bundle_dir / 'manifest.json').is_file() else tuple(
        path.name for path in bundle_dir.iterdir() if path.is_file())
    files = {'bundle/' + name: bundle_dir / name for name in names}
    source = _current_key(description['intrinsics_source'])
    version = _version_id(serial=serial, lens='front', source=source, files=files)
    return dict(
        serial=serial,
        status=status,
        source=source,
        version=version,
        files=files,
        parent=_version_directory(serial, 'front', source, version).parent,
        note=note,
        summary=summary,
    )


def register_transaction(
    *,
    front: dict | None = None,
    base_tag: dict | None = None,
    rear: dict | None = None,
) -> dict:
    """在单次设备库事务中验证、写入不可变版本并原子提交 index.json。"""
    front_plan = _prepare_front_registration(**front) if front is not None else None
    front_serial = front_plan['serial'] if front_plan is not None else None
    bt_plan = (
        _prepare_base_tag_registration(
            **base_tag,
            require_existing_device=not (
                front_serial is not None
                and (base_tag.get('camera_serial') or front_serial) == front_serial
            ),
        )
        if base_tag is not None else None
    )
    rear_plan = _prepare_rear_registration(**rear) if rear is not None else None
    if front_plan is not None and bt_plan is not None and bt_plan['serial'] != front_plan['serial']:
        raise RegistryError(f'事务中的 front ({front_plan["serial"]}) 与 base_tag ({bt_plan["serial"]}) 相机序列号不一致')
    if front_plan is not None and rear_plan is not None and rear_plan['serial'] != front_plan['serial']:
        raise RegistryError(f'事务中的 front ({front_plan["serial"]}) 与 rear ({rear_plan["serial"]}) 相机序列号不一致')

    with locked(ROOT, '.registry.lock'):
        index = json.loads(json.dumps(load_index()))
        devices_map = index['devices']
        if front_plan is not None:
            store_version(
                front_plan['parent'],
                front_plan['version'],
                front_plan['files'],
                kind='umi_camera_calibration',
                serial=front_plan['serial'],
                lens='front',
                intrinsics_source=front_plan['source'],
                note=front_plan['note'],
                summary=front_plan['summary'],
            )
            previous = devices_map.get(front_plan['serial'], {})
            variants = dict(previous.get('calibration_sources', {}))
            variants[front_plan['source']] = front_plan['version']
            record = dict(
                previous,
                serial=front_plan['serial'],
                status=front_plan['status'],
                calibration_sources=variants,
            )
            if front_plan['note'] is not None:
                record['note'] = front_plan['note']
            devices_map[front_plan['serial']] = record
        if bt_plan is not None:
            serial = bt_plan['serial']
            if serial not in devices_map:
                raise UnknownCameraError(f'相机 {serial!r} 尚未登记；标定验收后执行 ./umi-calib.sh install。')
            store_version(
                bt_plan['parent'],
                bt_plan['version'],
                bt_plan['files'],
                kind='umi_base_tag_camera_extrinsic',
                serial=serial,
                tag_id=bt_plan['tag_id'],
                tag_size_mm=bt_plan['tag_size_mm'],
                note=bt_plan['note'],
                summary=bt_plan['summary'],
            )
            record = dict(devices_map[serial])
            record['base_tag_calibration'] = bt_plan['version']
            devices_map[serial] = record
        if rear_plan is not None:
            serial = rear_plan['serial']
            store_version(
                rear_plan['parent'],
                rear_plan['version'],
                rear_plan['files'],
                kind='umi_rear_calibration',
                serial=serial,
                lens='rear',
                intrinsics_source=rear_plan['key'],
                note=rear_plan['note'],
                summary=rear_plan['summary'],
            )
            previous = devices_map.get(serial, {})
            rear_sources = dict(previous.get('rear_calibration_sources', {}))
            rear_sources[rear_plan['key']] = rear_plan['version']
            devices_map[serial] = dict(
                previous,
                serial=serial,
                status=previous.get('status', 'active'),
                rear_calibration_sources=rear_sources,
            )
        save_index(index)
        result: dict = {}
        if front_plan is not None:
            result['front'] = get(front_plan['serial'], intrinsics_source=front_plan['source'])
        if bt_plan is not None:
            result['base_tag'] = dict(
                serial=bt_plan['serial'],
                version=bt_plan['version'],
                tag_id=bt_plan['tag_id'],
                tag_size_mm=bt_plan['tag_size_mm'],
            )
        if rear_plan is not None:
            result['rear'] = dict(
                serial=rear_plan['serial'],
                version=rear_plan['version'],
                source=rear_plan['key'],
            )
        return result


def register(serial: str, bundle_dir: Path, *, status: str = "active",
             note: str | None = None, summary: dict | None = None) -> dict:
    return register_transaction(
        front=dict(serial=serial, bundle_dir=bundle_dir, status=status, note=note, summary=summary)
    )['front']


def activate_version(version_id: str) -> dict:
    """将设备档案中已校验完整的历史不可变版本设为当前生效指针（原子回滚）。"""
    version_id = validate_id(version_id.strip())
    with locked(ROOT, '.registry.lock'):
        index = load_index()
        matches: list[tuple[str, str, str | None]] = []
        for serial in sorted(index['devices']):
            for lens in ('front', 'rear'):
                for source, directory in iter_version_directories(serial, lens):
                    if directory.name == version_id:
                        matches.append((serial, lens, source))
            for directory in iter_base_tag_version_directories(serial):
                if directory.name == version_id:
                    matches.append((serial, 'base_tag', None))
            for directory in iter_flange_camera_version_directories(serial):
                if directory.name == version_id:
                    matches.append((serial, 'flange_camera', None))
        if not matches:
            raise RegistryError(f'设备档案中找不到标定版本：{version_id}')
        if len(matches) > 1:
            raise RegistryError(f'标定版本 {version_id} 命中了多个设备，无法唯一切换')
        serial, lens, source = matches[0]
        record = index['devices'][serial]
        if lens == 'front':
            camera = read_front_version(serial, version_id)
            resolved_source = _current_key(camera['intrinsics_source'])
            variants = dict(record.get('calibration_sources', {}))
            variants[resolved_source] = version_id
            record['calibration_sources'] = variants
            save_index(index)
            return dict(serial=serial, lens='front', version=version_id, intrinsics_source=resolved_source)
        if lens == 'rear':
            path = rear_path(serial, version_id)
            camera, _ = calibration_assets.read_rear(path, serial=serial)
            resolved_source = _current_key(camera['intrinsics_source'])
            rear_sources = dict(record.get('rear_calibration_sources', {}))
            rear_sources[resolved_source] = version_id
            record['rear_calibration_sources'] = rear_sources
            save_index(index)
            return dict(serial=serial, lens='rear', version=version_id, intrinsics_source=resolved_source)
        if lens == 'base_tag':
            path = base_tag_path(serial, version_id)
            document = gripper_assets.read_base_tag_extrinsic(path)
            record['base_tag_calibration'] = version_id
            save_index(index)
            return dict(
                serial=serial,
                lens='base_tag',
                version=version_id,
                tag_id=document.get('tag_id'),
                tag_size_mm=document.get('tag_size_mm'),
            )
        path = flange_camera_path(serial, version_id)
        document = gripper_assets.read_flange_camera_geometry(path)
        record['flange_camera_calibration'] = version_id
        save_index(index)
        return dict(
            serial=serial,
            lens='flange_camera',
            version=version_id,
            arm=document.get('arm'),
            flange_link=document.get('flange_link'),
        )


def uninstall(serial: str) -> dict:
    """将指定相机的已安装标定从设备档案下线并清空其归档目录（不影响原片与结果目录）。"""
    serial = validate_id(serial.strip())
    with locked(ROOT, '.registry.lock'):
        idx = load_index()
        record = idx['devices'].get(serial)
        camera_dir = CAMERAS / serial
        if record is None and not camera_dir.exists():
            raise UnknownCameraError(f"相机 {serial} 尚未登记")
        removed_versions = 0
        if camera_dir.is_dir():
            for lens in ('front', 'rear'):
                removed_versions += sum(1 for _ in iter_version_directories(serial, lens))
            removed_versions += sum(1 for _ in iter_base_tag_version_directories(serial))
        idx['devices'].pop(serial, None)
        save_index(idx)
        if camera_dir.exists():
            shutil.rmtree(camera_dir)
    return dict(serial=serial, removed_versions=removed_versions)
