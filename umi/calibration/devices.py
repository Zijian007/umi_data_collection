"""设备标定登记、状态查询与退役。"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import NotRequired, TypedDict
from zoneinfo import ZoneInfo

from ruamel.yaml.error import YAMLError

from umi.calibration import reports, result_io, versions
from umi.calibration.models import Decision, Step
from umi.calibration.pipeline import runtime
from umi.devices import calibration_assets, gripper_assets, registry
from umi.infra import provenance as artifact_identity

_VERSION_ID_RE = re.compile(r'^(?:front|rear|base_tag|flange_camera)_[A-Za-z0-9_-]+$')


def activation_status(doc):
    result = dict(checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'))
    subject = doc['subject']
    if subject['lens'] != 'front' or not subject.get('parameter_sha256'):
        return dict(result, state='unavailable', message='未查询工作镜头默认标定')
    try:
        selected = registry.get(subject['serial'], intrinsics_source=subject.get('intrinsics_source', 'measured'))
        if artifact_identity.file_hash(Path(selected['json'])) == subject['parameter_sha256']:
            return dict(result, state='active', message='本报告已设为该设备此参数来源的当前标定', version=selected['calibration_version'])
        return dict(result, state='inactive', message='当前设备仍使用该来源的其他标定版本；本报告版本未启用')
    except registry.UnknownCameraError:
        return dict(result, state='inactive', message='该相机尚未登记，因此本报告版本未启用')
    except (OSError, ValueError, KeyError, registry.RegistryError) as error:
        return dict(result, state='unavailable', message=f'无法确认：{error}')


def lookup_sibling_lens(serial: str, lens: str, *, intrinsics_source: str = 'measured') -> dict | None:
    """Read-only lookup of the installed opposite lens for same-camera front/rear cross-checks."""
    if lens not in ('front', 'rear'):
        return None
    other_lens = 'rear' if lens == 'front' else 'front'
    try:
        if other_lens == 'front':
            selected = registry.get(serial, intrinsics_source=intrinsics_source)
            if selected.get('calibration_owner', serial) != serial:
                return None
            json_path = Path(selected['json'])
            parsed = calibration_assets.read_basalt(json_path)
            version = selected['calibration_version']
            source = selected['intrinsics_source']
        else:
            version = registry.current_rear_version(serial, intrinsics_source)
            if version is None:
                return None
            json_path = registry.rear_path(serial, version)
            parsed, _ = calibration_assets.read_rear(json_path, serial=serial, expected_source=intrinsics_source)
            source = parsed['intrinsics_source']
        return dict(
            serial=serial,
            lens=other_lens,
            version=version,
            origin='registry',
            intrinsics_source=source,
            parameter_sha256=artifact_identity.file_hash(json_path),
            parameters=dict(
                p=list(parsed['p']),
                q_xyzw=list(parsed['q_xyzw']),
                cam_time_offset_ns=int(parsed['cam_time_offset_ns']),
            ),
        )
    except (OSError, ValueError, KeyError, registry.RegistryError, calibration_assets.CalibrationError):
        return None


def candidate_sibling_lens(output: Path) -> dict | None:
    """Load an unsolved-install batch candidate result as a peer sibling for paired cross-lens checks."""
    output = Path(output).expanduser().resolve()
    try:
        doc = result_io.load_result(output, complete=True)
        subject = doc['subject']
        lens = subject.get('lens')
        serial = subject.get('serial')
        if lens not in ('front', 'rear') or not serial:
            return None
        json_path = result_io.validate_subject(output, doc)
        parsed = calibration_assets.read_basalt(json_path)
        return dict(
            serial=serial,
            lens=lens,
            version='batch_candidate',
            origin='batch',
            intrinsics_source=subject.get('intrinsics_source', 'measured'),
            parameter_sha256=artifact_identity.file_hash(json_path),
            parameters=dict(
                p=list(parsed['p']),
                q_xyzw=list(parsed['q_xyzw']),
                cam_time_offset_ns=int(parsed['cam_time_offset_ns']),
            ),
        )
    except (OSError, ValueError, KeyError, calibration_assets.CalibrationError):
        return None


class RejectedResult(ValueError):
    """Complete evidence did not pass quality policy; distinct from an invalid result."""


def _installable(output, lens, *, camera_serial=None):
    doc = result_io.load_result(output, complete=True)
    if doc['operation'] != 'calibrate' or doc['subject']['lens'] != lens:
        raise ValueError('只能安装对应镜头的完整标定结果')
    if camera_serial and camera_serial != doc['subject']['serial']:
        raise ValueError('目标相机序列号与测量所属相机不一致，不能改写设备身份')
    required = [Step.INTRINSICS, Step.CAMERA_IMU, Step.GRAVITY, Step.TRAJECTORY]
    if not all(step in doc['measurements'] for step in required) or not doc.get('evaluation'):
        raise ValueError('缺少完整验收证据')
    decision = Decision(doc['evaluation']['decision'])
    if decision == Decision.INCOMPLETE:
        raise ValueError('证据不完整，不能安装')
    if not decision.installable:
        raise RejectedResult('验收未通过，不能安装；请检查报告并修正后重新标定')
    return doc


def _calibration_summary(doc: dict, *, output: Path | None = None) -> dict:
    measurements = doc.get('measurements') or {}
    summary: dict[str, float | str] = {}
    intrinsics = (measurements.get(Step.INTRINSICS) or {}).get('data') or {}
    a_px = (intrinsics.get('solver') or {}).get('mean_reprojection_px')
    if a_px is None:
        a_px = (((intrinsics.get('image_validation') or {}).get('heldout_pixels') or {}).get('rms'))
    if a_px is None:
        a_px = (((intrinsics.get('factory') or {}).get('validation') or {}).get('heldout_pixels') or {}).get('rms')
    if isinstance(a_px, (int, float)):
        summary['a_reproj_px'] = round(float(a_px), 3)
    cam_imu = (measurements.get(Step.CAMERA_IMU) or {}).get('data') or {}
    b_px = (cam_imu.get('solver') or {}).get('mean_reprojection_px')
    if isinstance(b_px, (int, float)):
        summary['b_reproj_px'] = round(float(b_px), 3)
    toff_ns = cam_imu.get('cam_time_offset_ns')
    if toff_ns is None and output is not None:
        try:
            cal_path = output / 'calibration.json'
            if cal_path.is_file():
                toff_ns = calibration_assets.read_basalt(cal_path).get('cam_time_offset_ns')
        except (OSError, ValueError):
            toff_ns = None
    if isinstance(toff_ns, (int, float)):
        summary['toff_ms'] = round(float(toff_ns) / 1e6, 3)
    trajectory = (measurements.get(Step.TRAJECTORY) or {}).get('data') or {}
    c_ate = trajectory.get('ate_se3_rmse_mm')
    if isinstance(c_ate, (int, float)):
        summary['c_ate_mm'] = round(float(c_ate), 2)
    ext_src = None
    if output is not None:
        manifest_path = output / 'manifest.json'
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
                ext_src = (manifest.get('provenance') or {}).get('extrinsics_source')
            except (OSError, ValueError):
                ext_src = None
    if not ext_src:
        ext_src = ((doc.get('diagnostics') or {}).get('joint_refinement') or {}).get('extrinsics_source')
    if ext_src in ('dual_aprilgrid_joint', 'dual_poster_joint'):
        summary['extrinsics_source'] = ext_src
    return summary


def _base_tag_followup_dir(doc) -> Path | None:
    bt_inputs = (doc.get('inputs') or {}).get('base_tag') or {}
    target_path = (bt_inputs.get('target_video') or {}).get('path')
    return Path(target_path).parent if target_path else None


def _prepare_front_install(output: Path, *, camera_serial: str | None = None) -> dict:
    doc = _installable(output, 'front', camera_serial=camera_serial)
    extrinsic_path: Path | None = None
    has_failed_base_tag = False
    followup_dir: Path | None = None
    bt_eval = (doc.get('evaluation') or {}).get('base_tag')
    if bt_eval is not None:
        if Decision(bt_eval['decision']).installable:
            candidate = output / 'base_tag_extrinsic.json'
            if not candidate.is_file():
                raise ValueError('包含已通过的 E 段验收，但缺少 base_tag_extrinsic.json')
            extrinsic_path = candidate
        else:
            has_failed_base_tag = True
            followup_dir = _base_tag_followup_dir(doc)
    summary = _calibration_summary(doc, output=output) or None
    serial = doc['subject']['serial']
    front_req = dict(
        serial=serial,
        bundle_dir=output,
        status='active',
        note=f'umi-calib install from {output}',
        summary=summary,
    )
    bt_req = (
        dict(
            source=extrinsic_path,
            camera_serial=serial,
            note=f'umi-calib install from {output}',
        )
        if extrinsic_path is not None else None
    )
    return dict(
        doc=doc,
        summary=summary,
        front_req=front_req,
        bt_req=bt_req,
        has_failed_base_tag=has_failed_base_tag,
        followup_dir=followup_dir,
    )


def _finalize_front_install(output: Path, plan: dict, device: dict) -> None:
    doc = plan['doc']
    doc['activation'] = activation_status(doc)
    result_io.write(output, doc)
    reports.write_report(output, doc)
    archived = Path(device['dir']).parent / 'report.txt'
    if not archived.exists():
        shutil.copyfile(output / 'report.txt', archived)


def _prepare_rear_install(measurement: Path, *, camera_serial: str | None = None) -> dict:
    output = measurement.parent
    doc = _installable(output, 'rear', camera_serial=camera_serial)
    raw = json.loads(measurement.read_text())
    expected = json.loads(result_io.validate_subject(output, doc).read_text())
    metadata = raw.pop('validation')
    if (
        raw.pop('kind') != 'umi_rear_calibration'
        or raw.pop('camera_serial') != doc['subject']['serial']
        or raw.pop('lens') != 'rear'
        or metadata['evidence_fingerprint'] != result_io.fingerprint(doc)
    ):
        raise ValueError('环境镜头文件与当前验收身份不一致')
    raw.pop('parameters')
    origin = raw.pop('provenance', {})
    manifest = json.loads((output / 'manifest.json').read_text())
    if origin != manifest.get('provenance', {}):
        raise ValueError('环境镜头来源记录与验收清单不一致')
    if (
        raw != expected
        or metadata['C'] != result_io.measurement(doc, Step.TRAJECTORY)
        or metadata['D'] != result_io.measurement(doc, Step.GRAVITY)
    ):
        raise ValueError('环境镜头文件与当前参数或证据不一致')
    summary = _calibration_summary(doc, output=output) or None
    return dict(
        doc=doc,
        summary=summary,
        rear_req=dict(
            source=measurement,
            note=f'umi-calib install from {output}',
            summary=summary,
        ),
    )


def install_bundle(output: Path, camera_serial: str | None = None) -> int:
    output = Path(output).expanduser().resolve()
    try:
        with versions.lock_output(output):
            plan = _prepare_front_install(output, camera_serial=camera_serial)
            committed = registry.register_transaction(
                front=plan['front_req'],
                base_tag=plan['bt_req'],
            )
            device = committed['front']
            base_tag_record = committed.get('base_tag')
            _finalize_front_install(output, plan, device)
    except RejectedResult as error:
        runtime.console.write(str(error), state='失败')
        return 1
    except (OSError, ValueError, KeyError, RuntimeError, registry.RegistryError, calibration_assets.CalibrationError) as error:
        runtime.console.write(f'不能安装标定：{error}', state='失败')
        return 2
    if base_tag_record is not None:
        suffix = f" + base_tag (id {base_tag_record['tag_id']})"
    elif plan['has_failed_base_tag']:
        followup_dir = plan['followup_dir']
        hint = f'；修正后单独补跑：./umi-calib.sh base-tag {followup_dir} --install' if followup_dir else ''
        suffix = f'（E 段 base_tag 未通过，未登记{hint}）'
    else:
        suffix = ''
    summary = plan['summary']
    joint_tag = '（双板联合精修）' if (summary or {}).get('extrinsics_source') in ('dual_aprilgrid_joint', 'dual_poster_joint') else ''
    runtime.console.write(
        f"已更新当前标定：相机 {device['serial']}；front / {device['intrinsics_source']}{joint_tag}{suffix}",
        state='完成',
    )
    return 0


def _install_base_tag_asset(asset: Path, *, camera_serial: str | None = None) -> int:
    asset = Path(asset).expanduser().resolve()
    try:
        result = registry.register_base_tag(
            asset,
            camera_serial=camera_serial,
            note=f'umi-calib install from {asset}',
        )
    except (OSError, ValueError, KeyError, RuntimeError, registry.RegistryError) as error:
        runtime.console.write(f'不能安装 base_tag 外参：{error}', state='失败')
        return 2
    runtime.console.write(
        f"已更新当前标定：相机 {result['serial']}；base_tag (id {result['tag_id']})",
        state='完成',
    )
    return 0


def _sync_derived_flange_cameras(serial: str, version: str) -> None:
    updated, skipped = gripper_assets.refresh_derived_flange_cameras(
        serial, version, registry.flange_camera_path(serial, version),
    )
    for path in updated:
        runtime.console.write(f'已同步刷新跨手派生外参：{path.name} ← {version}', state='完成')
    for path, reason in skipped:
        runtime.console.write(f'未刷新跨手派生外参 {path.name}：{reason}', state='提醒')


def _install_flange_camera_asset(asset: Path, *, camera_serial: str | None = None) -> int:
    asset = Path(asset).expanduser().resolve()
    try:
        result = registry.register_flange_camera(
            asset,
            camera_serial=camera_serial,
            note=f'umi-calib install from {asset}',
        )
    except (OSError, ValueError, KeyError, RuntimeError, registry.RegistryError) as error:
        runtime.console.write(f'不能安装 flange_camera 外参：{error}', state='失败')
        return 2
    arm_text = f" ({result['arm']})" if result.get('arm') else ''
    runtime.console.write(
        f"已更新当前标定：相机 {result['serial']}；flange_camera{arm_text} → {result['version']}",
        state='完成',
    )
    _sync_derived_flange_cameras(result['serial'], result['version'])
    return 0


def _install_rear_asset(measurement: Path, *, camera_serial: str | None = None) -> int:
    measurement = Path(measurement).expanduser().resolve()
    output = measurement.parent
    try:
        with versions.lock_output(output):
            plan = _prepare_rear_install(measurement, camera_serial=camera_serial)
            result = registry.register_transaction(rear=plan['rear_req'])['rear']
            summary = plan['summary']
    except RejectedResult as error:
        runtime.console.write(str(error), state='失败')
        return 1
    except (OSError, ValueError, KeyError, RuntimeError, registry.RegistryError, calibration_assets.CalibrationError) as error:
        runtime.console.write(f'不能安装标定：{error}', state='失败')
        return 2
    joint_tag = '（双板联合精修）' if (summary or {}).get('extrinsics_source') in ('dual_aprilgrid_joint', 'dual_poster_joint') else ''
    runtime.console.write(
        f"已更新当前标定：相机 {result['serial']}；rear / {result.get('source') or result.get('intrinsics_source', 'measured')}{joint_tag}",
        state='完成',
    )
    return 0


def install_pair(front_output: Path, rear_output: Path, *, camera_serial: str | None = None) -> int:
    """在单次原子事务中同时校验并安装 front（含可选 base_tag）与 rear 标定产物，避免部分提交。"""
    front_dir = Path(front_output).expanduser().resolve()
    rear_dir = Path(rear_output).expanduser().resolve()
    rear_measurement = rear_dir / 'rear_calibration.json'
    if not rear_measurement.is_file():
        runtime.console.write(f'不能安装成对标定：缺少 {rear_measurement}', state='失败')
        return 2
    try:
        with versions.lock_output(front_dir), versions.lock_output(rear_dir):
            front_plan = _prepare_front_install(front_dir, camera_serial=camera_serial)
            rear_plan = _prepare_rear_install(rear_measurement, camera_serial=camera_serial)
            front_serial = front_plan['doc']['subject']['serial']
            rear_serial = rear_plan['doc']['subject']['serial']
            if front_serial != rear_serial:
                raise ValueError(f'双镜头序列号不一致：front={front_serial}, rear={rear_serial}')
            committed = registry.register_transaction(
                front=front_plan['front_req'],
                base_tag=front_plan['bt_req'],
                rear=rear_plan['rear_req'],
            )
            device = committed['front']
            base_tag_record = committed.get('base_tag')
            rear_result = committed['rear']
            _finalize_front_install(front_dir, front_plan, device)
    except RejectedResult as error:
        runtime.console.write(str(error), state='失败')
        return 1
    except (OSError, ValueError, KeyError, RuntimeError, registry.RegistryError, calibration_assets.CalibrationError) as error:
        runtime.console.write(f'不能安装双镜头标定：{error}', state='失败')
        return 2

    front_summary = front_plan['summary']
    rear_summary = rear_plan['summary']
    joint_tag = '（双板联合精修）' if (
        (front_summary or {}).get('extrinsics_source') in ('dual_aprilgrid_joint', 'dual_poster_joint')
        or (rear_summary or {}).get('extrinsics_source') in ('dual_aprilgrid_joint', 'dual_poster_joint')
    ) else ''
    suffix = f" + base_tag (id {base_tag_record['tag_id']})" if base_tag_record is not None else ''
    runtime.console.write(
        f"已更新当前标定：相机 {device['serial']}；front / {device['intrinsics_source']}{suffix} + "
        f"rear / {rear_result.get('source', 'measured')}{joint_tag}",
        state='完成',
    )
    return 0


def _activate_archived_version(version_id: str) -> int:
    try:
        result = registry.activate_version(version_id)
    except (OSError, ValueError, KeyError, RuntimeError, registry.RegistryError, calibration_assets.CalibrationError) as error:
        runtime.console.write(f'不能切换到标定版本 {version_id}：{error}', state='失败')
        return 2
    if result['lens'] == 'base_tag':
        detail = f"base_tag (id {result.get('tag_id')})"
    elif result['lens'] == 'flange_camera':
        arm_text = f" ({result['arm']})" if result.get('arm') else ''
        detail = f'flange_camera{arm_text}'
    else:
        detail = f"{result['lens']} / {result.get('intrinsics_source', 'measured')}"
    runtime.console.write(
        f"已切换当前标定：相机 {result['serial']}；{detail} → {result['version']}",
        state='完成',
    )
    if result['lens'] == 'flange_camera':
        _sync_derived_flange_cameras(result['serial'], result['version'])
    return 0


def _resolve_lens_result(lens_dir: Path) -> Path:
    candidates = [
        path for path in (lens_dir / 'calibration_result', lens_dir / 'calibration_result_factory')
        if path.is_dir() and not path.is_symlink()
    ]
    if not candidates:
        raise ValueError(f'{lens_dir} 下未找到标定结果目录（calibration_result）')
    return max(candidates, key=lambda path: path.stat().st_mtime)


def install(asset: Path | str, *, camera_serial: str | None = None) -> int:
    """Install a validated result directory, lens/date directory, JSON asset, or switch to an archived version ID."""
    raw_text = str(asset).strip()
    candidate_path = Path(raw_text).expanduser()
    if (
        not candidate_path.exists()
        and '/' not in raw_text
        and '\\' not in raw_text
        and _VERSION_ID_RE.fullmatch(raw_text)
    ):
        return _activate_archived_version(raw_text)

    resolved = candidate_path.resolve()
    if resolved.is_file():
        try:
            payload = json.loads(resolved.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            payload = None
        if isinstance(payload, dict) and payload.get('kind') == 'umi_base_tag_camera_extrinsic':
            return _install_base_tag_asset(resolved, camera_serial=camera_serial)
        if isinstance(payload, dict) and 'T_camera_flange' in payload:
            return _install_flange_camera_asset(resolved, camera_serial=camera_serial)
        return _install_rear_asset(resolved, camera_serial=camera_serial)

    if resolved.is_dir() and not (resolved / 'run' / 'record.json').is_file() and not (resolved / 'rear_calibration.json').is_file():
        lens_dirs = [resolved / name for name in ('front', 'rear') if (resolved / name).is_dir()]
        if lens_dirs:
            if len(lens_dirs) == 2:
                has_measured_pair = (
                    (resolved / 'front' / 'calibration_result').is_dir()
                    and (resolved / 'rear' / 'calibration_result').is_dir()
                )
                has_factory_only = (
                    not has_measured_pair
                    and (resolved / 'front' / 'calibration_result_factory').is_dir()
                    and (resolved / 'rear' / 'calibration_result_factory').is_dir()
                )
                if not has_factory_only:
                    from umi.calibration import joint

                    try:
                        refinement = joint.inspect_session_refinement(resolved)
                    except ValueError as error:
                        runtime.console.write(str(error), state='失败')
                        return 2
                    if refinement['state'] == 'valid':
                        runtime.console.write(f'检测到已通过的双板联合精修结果，优先安装：{resolved / "dual/calibration_result"}')
                        return install_pair(
                            refinement['front_output'],
                            refinement['rear_output'],
                            camera_serial=camera_serial,
                        )
                    if refinement['state'] != 'absent':
                        runtime.console.write(
                            f"{refinement['reason']}（如需改用单目结果，请先移走或删除 {resolved / 'dual'}）",
                            state='失败',
                        )
                        return 1
            exit_code = 0
            for lens_dir in lens_dirs:
                try:
                    latest = _resolve_lens_result(lens_dir)
                except ValueError as error:
                    runtime.console.write(str(error), state='失败')
                    return 2
                code = install(latest, camera_serial=camera_serial)
                if code != 0:
                    exit_code = code
                    if lens_dir.name == 'front':
                        break
            return exit_code
        if resolved.name in ('front', 'rear'):
            try:
                resolved = _resolve_lens_result(resolved)
            except ValueError as error:
                runtime.console.write(str(error), state='失败')
                return 2

    measurement = resolved / 'rear_calibration.json'
    if measurement.is_file():
        return _install_rear_asset(measurement, camera_serial=camera_serial)
    return install_bundle(resolved, camera_serial=camera_serial)


def list_devices(*, kit: str | None = None, json_output: bool = False, show_all: bool = False) -> int:
    exit_code = None
    try:
        inventory_report = report(kit=kit)
    except READ_ERRORS as error:
        inventory_report = dict(schema_version=1, ok=False, errors=[str(error)])
        exit_code = 2
    if json_output:
        print(json.dumps(inventory_report, ensure_ascii=False, indent=2))
    else:
        reports.show_inventory(inventory_report, show_all=show_all)
        if inventory_report.get('devices') == []:
            print('设备档案是空的')
    return exit_code if exit_code is not None else (0 if inventory_report['ok'] else 1)


def uninstall(camera_serials: list[str] | str) -> int:
    serials = [camera_serials] if isinstance(camera_serials, str) else list(camera_serials)
    exit_code = 0
    for serial in serials:
        try:
            removed = registry.uninstall(serial)
        except registry.RegistryError as error:
            runtime.console.write(str(error), state="失败")
            exit_code = 2
            continue
        count = removed['removed_versions']
        runtime.console.write(
            f"已下线相机 {removed['serial']} 的标定档案（清理 {count} 个版本；原片与结果目录未改动）",
            state="完成",
        )
    return exit_code


READ_ERRORS = (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError, YAMLError)


class LensVersionStatus(TypedDict):
    version: str | None
    lens: str
    ok: bool
    intrinsics_source: NotRequired[str]
    extrinsics_source: NotRequired[str]
    verdict: NotRequired[str]
    error: NotRequired[str]
    default: NotRequired[bool]
    current: NotRequired[bool]
    installed_at: NotRequired[str | None]
    summary: NotRequired[dict]
    legacy_resolution: NotRequired[bool]
    note: NotRequired[str]
    tag_id: NotRequired[int | None]
    tag_size_mm: NotRequired[float | None]
    arm: NotRequired[str | None]
    flange_link: NotRequired[str | None]


class DeviceStatus(TypedDict):
    serial: str
    status: str | None
    front_default: str | None
    base_tag_default: NotRequired[str | None]
    flange_camera_default: NotRequired[str | None]
    calibration_owner: str
    calibration_sources: dict[str, str]
    versions: list[LensVersionStatus]
    errors: list[str]
    ok: bool


class ArmCalibrationStatus(TypedDict):
    serial: str
    status: str | None
    errors: list[str]
    front: LensVersionStatus
    rear: LensVersionStatus
    base_tag: NotRequired[LensVersionStatus]
    flange_camera: NotRequired[LensVersionStatus]
    front_calibration_available: bool
    dual_calibrations_available: bool
    ok: bool


class KitStatus(TypedDict):
    id: str
    arms: dict[str, ArmCalibrationStatus]
    errors: list[str]
    scope: str
    combination_validation: str
    ok: bool


class InventoryReport(TypedDict):
    schema_version: int
    ok: bool
    devices: NotRequired[list[DeviceStatus]]
    kit: NotRequired[KitStatus]
    errors: NotRequired[list[str]]


def _manifest_metadata(directory: Path) -> tuple[str | None, dict | None]:
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        return None, None
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None, None
    installed_at = manifest.get('installed_at')
    if not isinstance(installed_at, str) or not installed_at:
        mtime = datetime.fromtimestamp(manifest_path.stat().st_mtime, ZoneInfo('Asia/Shanghai'))
        installed_at = mtime.isoformat(timespec='seconds')
    summary = manifest.get('summary') if isinstance(manifest.get('summary'), dict) else None
    return installed_at, summary


def _is_intact_legacy_1440(serial: str, version: str, lens: str) -> bool:
    """True only for hash-intact archived 1440×1440 KB4 versions replaced by 1920."""
    try:
        directory = registry.find_version(serial, lens, version)
        manifest = registry.version_assets(directory)
        expected_kind = 'umi_camera_calibration' if lens == 'front' else 'umi_rear_calibration'
        if manifest.get('kind') != expected_kind or manifest.get('serial') != serial:
            return False
        if lens == 'front':
            json_path = calibration_assets.calibration_path(directory / 'bundle')
        else:
            json_path = directory / 'rear_calibration.json'
        raw = json.loads(json_path.read_text(encoding='utf-8'))
        raw = raw.get('value0') or raw
        camera = raw['intrinsics'][0]
        resolution = list(raw['resolution'][0])
        return camera.get('camera_type') == 'kb4' and resolution == [1440, 1440]
    except READ_ERRORS:
        return False


def base_tag_version(serial: str, version: str) -> LensVersionStatus:
    status: LensVersionStatus = dict(version=version, lens='base_tag', ok=False)
    try:
        path = registry.base_tag_path(serial, version)
        document = gripper_assets.read_base_tag_extrinsic(path)
        status['tag_id'] = document.get('tag_id')
        status['tag_size_mm'] = document.get('tag_size_mm')
        installed_at, summary = _manifest_metadata(path.parent)
        if installed_at:
            status['installed_at'] = installed_at
        if summary is None:
            raw_doc = json.loads(path.read_text(encoding='utf-8'))
            metrics = raw_doc.get('provenance') or raw_doc.get('validation') or {}
            if isinstance(metrics, dict):
                summary = {
                    key: metrics[key]
                    for key in ('reprojection_rms_px', 'inlier_frames')
                    if key in metrics
                } or None
        if summary:
            status['summary'] = summary
        status['ok'] = True
    except READ_ERRORS as error:
        status['error'] = str(error)
    return status


def flange_camera_version(serial: str, version: str) -> LensVersionStatus:
    status: LensVersionStatus = dict(version=version, lens='flange_camera', ok=False)
    try:
        path = registry.flange_camera_path(serial, version)
        document = gripper_assets.read_flange_camera_geometry(path)
        status['arm'] = document.get('arm')
        status['flange_link'] = document.get('flange_link')
        installed_at, summary = _manifest_metadata(path.parent)
        if installed_at:
            status['installed_at'] = installed_at
        if summary is None:
            metrics = document.get('calibration_summary')
            if isinstance(metrics, dict):
                summary = {
                    key: metrics[key]
                    for key in ('reproj_rmse_px', 'loop_board_trans_rms_mm', 'loop_board_rot_rms_deg', 'used_poses')
                    if key in metrics
                } or None
        if summary:
            status['summary'] = summary
        status['ok'] = True
    except READ_ERRORS as error:
        status['error'] = str(error)
    return status


def lens_version(
    serial: str,
    version: str,
    lens: str,
    *,
    expected_source: str | None = None,
    archived: bool = False,
) -> LensVersionStatus:
    lens_status: LensVersionStatus = dict(version=version, lens=lens, ok=False)
    try:
        if lens == 'front':
            camera = registry.read_front_version(serial, version)
            source = camera['intrinsics_source']
            lens_status['intrinsics_source'] = source
            calibration_assets.require_intrinsics_source(camera, expected_source, label=f'{serial} {lens}')
            version_dir = Path(camera['dir']).parent
            ext_src = (camera.get('intrinsics_provenance') or {}).get('extrinsics_source')
        else:
            path = registry.rear_path(serial, version)
            camera, metadata = calibration_assets.read_rear(path, serial=serial, expected_source=expected_source)
            source = camera['intrinsics_source']
            lens_status['verdict'] = metadata['validation']['verdict']
            version_dir = path.parent
            ext_src = (metadata.get('provenance') or {}).get('extrinsics_source')
        installed_at, summary = _manifest_metadata(version_dir)
        if installed_at:
            lens_status['installed_at'] = installed_at
        if summary:
            lens_status['summary'] = summary
            if not ext_src and isinstance(summary.get('extrinsics_source'), str):
                ext_src = summary['extrinsics_source']
        if isinstance(ext_src, str) and ext_src:
            lens_status['extrinsics_source'] = ext_src
        lens_status['intrinsics_source'] = source
        lens_status['ok'] = True
    except READ_ERRORS as error:
        if archived and _is_intact_legacy_1440(serial, version, lens):
            lens_status['ok'] = True
            lens_status['legacy_resolution'] = True
            if expected_source is not None:
                lens_status['intrinsics_source'] = expected_source
            lens_status['note'] = '历史 1440 归档（已由 1920 替代）'
            installed_at, _ = _manifest_metadata(registry.find_version(serial, lens, version))
            if installed_at:
                lens_status['installed_at'] = installed_at
        else:
            lens_status['error'] = str(error)
    return lens_status


def device_inventory() -> list[DeviceStatus]:
    device_statuses: list[DeviceStatus] = []
    for serial, device_record in sorted(registry.load_index()['devices'].items()):
        device_status: DeviceStatus = dict(
            serial=serial,
            status=device_record.get('status'),
            front_default=registry.default_front_version(device_record),
            base_tag_default=device_record.get('base_tag_calibration'),
            flange_camera_default=device_record.get('flange_camera_calibration'),
            calibration_owner=device_record.get('calibration_owner', serial),
            calibration_sources=device_record.get('calibration_sources', {}),
            versions=[],
            errors=[],
            ok=False,
        )
        if device_status['front_default'] is not None or device_status['calibration_sources']:
            try:
                registry.get(serial)
                for source, version in device_status['calibration_sources'].items():
                    registry.get(serial, calibration=version, intrinsics_source=source)
            except READ_ERRORS as error:
                device_status['errors'].append(str(error))
        # Inventory reports every immutable version, while the index only stores
        # one current pointer per lens/source.  A damaged historical asset is
        # visible in the report but does not alter the current kit selection.
        for lens in ('front', 'rear'):
            current = device_record.get('calibration_sources' if lens == 'front' else 'rear_calibration_sources', {})
            current_by_version = {identity: source for source, identity in current.items()}
            active_versions = set(current_by_version)
            if lens == 'front' and device_status['front_default'] is not None:
                active_versions.add(device_status['front_default'])
            for source, directory in registry.iter_version_directories(serial, lens):
                identity = directory.name
                is_current = identity in active_versions
                version = lens_version(
                    serial,
                    identity,
                    lens,
                    expected_source=current_by_version.get(identity, source),
                    archived=not is_current,
                )
                version['current'] = is_current
                version['default'] = (lens == 'front' and device_status['calibration_owner'] == serial
                                      and identity == device_status['front_default'])
                device_status['versions'].append(version)
            # Keep a clear failure row when an index pointer references a
            # missing version, instead of silently hiding the broken binding.
            seen = {row['version'] for row in device_status['versions'] if row['lens'] == lens}
            for source, identity in current.items():
                if identity in seen:
                    continue
                version = lens_version(serial, identity, lens, expected_source=source)
                version['current'] = True
                version['default'] = lens == 'front' and identity == device_status['front_default']
                device_status['versions'].append(version)
        for category, index_key, iter_fn, reader_fn in (
            ('base_tag', 'base_tag_calibration', registry.iter_base_tag_version_directories, base_tag_version),
            ('flange_camera', 'flange_camera_calibration', registry.iter_flange_camera_version_directories, flange_camera_version),
        ):
            current_id = device_record.get(index_key)
            for directory in iter_fn(serial):
                identity = directory.name
                version = reader_fn(serial, identity)
                version['current'] = identity == current_id
                version['default'] = identity == current_id
                device_status['versions'].append(version)
            seen_ids = {row['version'] for row in device_status['versions'] if row['lens'] == category}
            if current_id is not None and current_id not in seen_ids:
                version = reader_fn(serial, current_id)
                version['current'] = True
                version['default'] = True
                device_status['versions'].append(version)
        device_status['ok'] = not device_status['errors'] and all(version['ok'] for version in device_status['versions'])
        device_statuses.append(device_status)
    return device_statuses


def kit_status(name: str, *, intrinsics_source: str | None = None) -> KitStatus:
    from umi.solve.collection.kit import read_kit

    kit_report = dict(id=name, arms={}, errors=[],
                  scope='camera_calibration_bindings', combination_validation='not_checked')
    try:
        kit = read_kit(name, intrinsics_source=intrinsics_source)
        device_index = registry.load_index()['devices']
    except READ_ERRORS as error:
        kit_report.update(ok=False, errors=[str(error)])
        return kit_report
    for arm, arm_binding in kit['arms'].items():
        serial = arm_binding['serial']
        device_record = device_index.get(serial, {})
        arm_status = dict(serial=serial, status=device_record.get('status'), errors=[])
        if device_record.get('status') != 'active':
            arm_status['errors'].append('新采集需要已启用的本设备标定（设备未登记或为样例）')
        if device_record.get('calibration_owner', serial) != serial:
            arm_status['errors'].append('套件不能借用其他设备或样例的标定')
        expected_source = arm_binding.get('intrinsics_source')
        arm_status['front'] = lens_version(serial, arm_binding['calibration'], 'front', expected_source=expected_source)
        expected_source = arm_binding.get('rear_intrinsics_source') or expected_source or arm_status['front'].get('intrinsics_source')
        rear = arm_binding.get('rear_calibration')
        arm_status['rear'] = (lens_version(serial, rear, 'rear', expected_source=expected_source) if rear else
                       dict(version=None, lens='rear', ok=False, error='未绑定 rear 当前标定'))
        if not rear and arm_binding.get('rear_intrinsics_source') == 'factory':
            arm_status['rear'].update(intrinsics_source='factory',
                error='将从原片工厂参数与 front B 推导；原片尚未检查，rear 未独立验收')
        base_tag_ok = True
        base_tag_cal = arm_binding.get('base_tag_calibration')
        gripper_bt = (arm_binding.get('gripper') or {}).get('base_tag')
        if base_tag_cal:
            arm_status['base_tag'] = base_tag_version(serial, base_tag_cal)
            base_tag_ok = arm_status['base_tag']['ok']
        elif isinstance(gripper_bt, dict) and gripper_bt.get('extrinsic'):
            arm_status['base_tag'] = dict(
                version=None,
                lens='base_tag',
                ok=True,
                tag_id=gripper_bt.get('id'),
                tag_size_mm=gripper_bt.get('size_mm'),
                note='kit.yaml 显式外参',
            )
        flange_ok = True
        flange_cal = arm_binding.get('flange_camera_calibration')
        gripper_fc = (arm_binding.get('gripper') or {}).get('flange_camera')
        if flange_cal:
            arm_status['flange_camera'] = flange_camera_version(serial, flange_cal)
            flange_ok = arm_status['flange_camera']['ok']
        elif gripper_fc:
            fc_status: LensVersionStatus = dict(version=None, lens='flange_camera', ok=True, note='配置路径')
            fc_path = Path(gripper_fc)
            if fc_path.is_file():
                try:
                    fc_doc = gripper_assets.read_flange_camera_geometry(fc_path)
                    fc_status['arm'] = fc_doc.get('arm')
                    fc_status['flange_link'] = fc_doc.get('flange_link')
                except READ_ERRORS as error:
                    fc_status['ok'] = False
                    fc_status['error'] = str(error)
            arm_status['flange_camera'] = fc_status
            flange_ok = fc_status['ok']
        arm_status['front_calibration_available'] = not arm_status['errors'] and arm_status['front']['ok']
        arm_status['dual_calibrations_available'] = arm_status['front_calibration_available'] and arm_status['rear']['ok']
        arm_status['ok'] = (
            arm_status['front_calibration_available']
            and (arm_status['rear']['ok'] if rear else True)
            and base_tag_ok
            and flange_ok
        )
        kit_report['arms'][arm] = arm_status
    kit_report['ok'] = all(arm_status['ok'] for arm_status in kit_report['arms'].values())
    return kit_report


def report(*, kit: str | None = None, intrinsics_source: str | None = None) -> InventoryReport:
    if intrinsics_source and kit is None:
        raise ValueError('来源选择需要同时指定 --kit')
    inventory_report: InventoryReport = dict(schema_version=1, devices=device_inventory(), ok=False)
    if kit is not None:
        inventory_report['kit'] = kit_status(kit, intrinsics_source=intrinsics_source)
        # Other devices' historical problems do not change this kit's binding verdict.
        inventory_report['ok'] = inventory_report['kit']['ok']
    else:
        inventory_report['ok'] = bool(inventory_report['devices']) and all(device['ok'] for device in inventory_report['devices'])
    return inventory_report
