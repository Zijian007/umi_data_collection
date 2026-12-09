"""解析套件、设备绑定和夹爪资产。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from umi.core.arms import ARMS, read_arms
from umi.devices import calibration_assets, gripper_assets, registry
from umi.infra.files import read_yaml
from umi.infra.paths import DEFAULT_GRIPPER_CONFIG as DEFAULT_GRIPPER
from umi.infra.paths import GRIPPERS_ROOT as GRIPPERS
from umi.infra.paths import KITS_ROOT as KITS
from umi.scene.collection.resolve import BATCH_FIELDS
from umi.scene.collection.resolve import require_keys
from umi.scene.collection.resolve import validate_name


def _resolve_asset_path(
    raw: str,
    directory: Path | None,
    *,
    allowed_roots: tuple[Path, ...],
    label: str,
) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f'{label} 需要文件路径')
    path = Path(raw)
    if directory is not None:
        if path.is_absolute():
            raise ValueError(f'{label} 请填写相对配置文件的文件路径')
        resolved = (directory / path).resolve()
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise ValueError(f'{label} 必须位于套件目录或共享夹爪目录内')
        return resolved
    if not path.is_absolute():
        raise ValueError('资产快照需要已解析的绝对路径')
    if path.exists():
        return path
    return path


def _validate_base_tag(
    spec: dict,
    directory: Path | None,
    *,
    allowed_roots: tuple[Path, ...],
) -> dict:
    require_keys(spec, {'id', 'size_mm', 'dictionary', 'extrinsic'}, {'id', 'size_mm'}, 'gripper.base_tag')
    if type(spec['id']) is not int or not 0 <= spec['id'] < 100:
        raise ValueError('gripper.base_tag.id 必须是 0–99 整数')
    if type(spec['size_mm']) not in (int, float) or not math.isfinite(spec['size_mm']) or spec['size_mm'] <= 0:
        raise ValueError('gripper.base_tag.size_mm 必须是正数')
    dictionary = spec.get('dictionary', 'DICT_4X4_100')
    if dictionary != 'DICT_4X4_100':
        raise ValueError('gripper.base_tag.dictionary 当前必须为 DICT_4X4_100')
    entry = dict(id=spec['id'], size_mm=float(spec['size_mm']), dictionary=dictionary)
    if 'extrinsic' in spec:
        ext_path = _resolve_asset_path(
            spec['extrinsic'], directory, allowed_roots=allowed_roots, label='gripper.base_tag.extrinsic'
        )
        if ext_path.suffix.lower() != '.json':
            raise ValueError('gripper.base_tag.extrinsic 需要 .json 文件')
        if directory is not None or ext_path.is_file():
            if not ext_path.is_file():
                raise ValueError(f'gripper.base_tag.extrinsic 文件不存在：{ext_path}')
            ext_doc = gripper_assets.read_base_tag_extrinsic(ext_path)
            if 'tag_id' in ext_doc and ext_doc['tag_id'] != entry['id']:
                raise ValueError(
                    f"gripper.base_tag.extrinsic 的 tag_id={ext_doc['tag_id']} 与 id={entry['id']} 不一致"
                )
            if (
                'tag_size_mm' in ext_doc
                and abs(float(ext_doc['tag_size_mm']) - entry['size_mm']) > 0.05
            ):
                raise ValueError(
                    f"gripper.base_tag.extrinsic 的 tag_size_mm={ext_doc['tag_size_mm']} 与 size_mm={entry['size_mm']} 不一致"
                )
        entry['extrinsic'] = str(ext_path)
    return entry


def gripper_paths(declaration: dict, directory: Path | None = None, *, require_flange: bool = True) -> dict:
    """解析夹爪与手眼外参路径及内联标签声明；路径可引用当前套件或共享 hardware/grippers/ 资产。"""
    required = {'flange_camera'} if require_flange else set()
    require_keys(declaration, {'flange_camera', 'mask', 'tag_distance', 'base_tag'}, required, 'gripper')
    allowed_roots = (directory.resolve().parent, GRIPPERS.resolve()) if directory is not None else ()
    resolved = {}
    for asset, value in declaration.items():
        if asset == 'base_tag':
            resolved[asset] = _validate_base_tag(value, directory, allowed_roots=allowed_roots)
            continue
        if asset == 'tag_distance' and isinstance(value, dict):
            resolved[asset] = gripper_assets.validate_tag_sizes(value)
            continue
        path = _resolve_asset_path(value, directory, allowed_roots=allowed_roots, label=f'gripper.{asset}')
        suffix = '.png' if asset == 'mask' else '.json'
        if path.suffix.lower() != suffix:
            raise ValueError(f'gripper.{asset} 需要 {suffix} 文件')
        resolved[asset] = str(path)
    if 'base_tag' in resolved and resolved['base_tag']['id'] in (0, 1) and 'tag_distance' in resolved:
        raise ValueError('base tag ID 不能与夹爪测距标签 0/1 冲突')
    return resolved


def resolve_gripper_profile_path(declaration: dict, kit_dir: Path) -> Path | None:
    """解析套件共享的 gripper.yaml 路径；若所有手均显式声明独立 flange_camera 则返回 None。"""
    raw = declaration.get('gripper')
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError('套件顶层 gripper 需要 .yaml 配置文件路径')
        allowed_roots = (kit_dir.resolve().parent, GRIPPERS.resolve())
        path = _resolve_asset_path(raw, kit_dir, allowed_roots=allowed_roots, label='gripper')
        if path.suffix.lower() not in ('.yaml', '.yml'):
            raise ValueError('套件顶层 gripper 需要 .yaml 配置文件')
        if not path.is_file():
            raise ValueError(f'套件夹爪配置文件不存在：{path}')
        return path
    arms = declaration.get('arms')
    if isinstance(arms, dict) and any(
        not isinstance(binding, dict)
        or not isinstance(binding.get('gripper'), dict)
        or 'flange_camera' not in binding['gripper']
        for binding in arms.values()
    ):
        if not DEFAULT_GRIPPER.is_file():
            raise ValueError(f'未配置单手 gripper.flange_camera，且默认夹爪配置不存在：{DEFAULT_GRIPPER}')
        return DEFAULT_GRIPPER.resolve()
    return None


def _load_gripper_profile(profile_path: Path, arm: str) -> dict:
    """读取共享 gripper.yaml 并解析指定手（left/right）的默认夹爪与法兰外参资产。"""
    document = read_yaml(profile_path)
    require_keys(
        document,
        {'flange_camera', 'mask', 'tag_distance', 'base_tag'},
        set(),
        f'夹爪配置 {profile_path.name}',
    )
    profile_dir = profile_path.parent
    allowed_roots = (profile_dir.resolve(), GRIPPERS.resolve())
    resolved: dict = {}
    for asset, value in document.items():
        if value is None:
            continue
        if asset == 'flange_camera':
            if isinstance(value, dict):
                if not value or value.keys() - set(ARMS):
                    raise ValueError('gripper.flange_camera 映射只能包含 left/right 键')
                arm_value = value.get(arm)
                if arm_value is None:
                    continue
                path = _resolve_asset_path(
                    arm_value, profile_dir, allowed_roots=allowed_roots, label=f'gripper.flange_camera.{arm}'
                )
            else:
                path = _resolve_asset_path(value, profile_dir, allowed_roots=allowed_roots, label='gripper.flange_camera')
            if path.suffix.lower() != '.json':
                raise ValueError('gripper.flange_camera 需要 .json 文件')
            resolved[asset] = str(path)
            continue
        if asset == 'tag_distance':
            if isinstance(value, dict):
                resolved[asset] = gripper_assets.validate_tag_sizes(value)
            else:
                path = _resolve_asset_path(value, profile_dir, allowed_roots=allowed_roots, label='gripper.tag_distance')
                if path.suffix.lower() != '.json':
                    raise ValueError('gripper.tag_distance 需要 .json 文件或内联配置')
                resolved[asset] = str(path)
            continue
        if asset == 'base_tag':
            require_keys(value, {'id', 'ids', 'size_mm', 'dictionary', 'extrinsic'}, {'size_mm'}, 'gripper.base_tag')
            entry = {k: v for k, v in value.items() if k != 'ids'}
            if 'ids' in value:
                ids = value['ids']
                if not isinstance(ids, dict) or ids.keys() - set(ARMS):
                    raise ValueError('gripper.base_tag.ids 只能包含 left/right 键')
                if arm not in ids:
                    continue
                entry['id'] = ids[arm]
            if 'id' not in entry:
                raise ValueError('gripper.base_tag 需要 id 或 ids')
            resolved[asset] = _validate_base_tag(entry, profile_dir, allowed_roots=allowed_roots)
            continue
        path = _resolve_asset_path(value, profile_dir, allowed_roots=allowed_roots, label=f'gripper.{asset}')
        suffix = '.png' if asset == 'mask' else '.json'
        if path.suffix.lower() != suffix:
            raise ValueError(f'gripper.{asset} 需要 {suffix} 文件')
        resolved[asset] = str(path)
    if 'base_tag' in resolved and resolved['base_tag']['id'] in (0, 1) and 'tag_distance' in resolved:
        raise ValueError('base tag ID 不能与夹爪测距标签 0/1 冲突')
    return resolved


def resolve_arm_gripper(declaration: dict, arm: str, kit_dir: Path | None) -> dict:
    """解析单手最终夹爪与法兰外参资产：共享 gripper.yaml（如有）与单手局部覆盖合并。"""
    binding = declaration['arms'][arm]
    arm_override = binding.get('gripper')
    if kit_dir is None:
        return gripper_paths(arm_override, None, require_flange=False)
    profile_path = resolve_gripper_profile_path(declaration, kit_dir)
    if profile_path is None:
        return gripper_paths(arm_override, kit_dir)
    merged = _load_gripper_profile(profile_path, arm)
    if arm_override is None:
        return merged
    if not isinstance(arm_override, dict):
        raise ValueError('gripper 必须为映射配置')
    require_keys(arm_override, {'flange_camera', 'mask', 'tag_distance', 'base_tag'}, set(), 'gripper')
    allowed_roots = (kit_dir.resolve().parent, GRIPPERS.resolve())
    for asset, value in arm_override.items():
        if value is None:
            if asset == 'flange_camera':
                raise ValueError('gripper.flange_camera 不能设为 null')
            merged.pop(asset, None)
            continue
        if asset == 'base_tag':
            if not isinstance(value, dict):
                raise ValueError('gripper.base_tag 必须为映射配置')
            base = dict(merged.get('base_tag', {}))
            base.update(value)
            # 只有显式来自当前 kit.yaml 的 extrinsic 才按 kit_dir 相对解析；继承的已是绝对路径。
            ext_dir = kit_dir if 'extrinsic' in value else None
            merged[asset] = _validate_base_tag(base, ext_dir, allowed_roots=allowed_roots)
            continue
        if asset == 'tag_distance':
            if isinstance(value, dict):
                base = dict(merged['tag_distance']) if isinstance(merged.get('tag_distance'), dict) else {}
                base.update(value)
                merged[asset] = gripper_assets.validate_tag_sizes(base)
            else:
                path = _resolve_asset_path(value, kit_dir, allowed_roots=allowed_roots, label='gripper.tag_distance')
                if path.suffix.lower() != '.json':
                    raise ValueError('gripper.tag_distance 需要 .json 文件或内联配置')
                merged[asset] = str(path)
            continue
        path = _resolve_asset_path(value, kit_dir, allowed_roots=allowed_roots, label=f'gripper.{asset}')
        suffix = '.png' if asset == 'mask' else '.json'
        if path.suffix.lower() != suffix:
            raise ValueError(f'gripper.{asset} 需要 {suffix} 文件')
        merged[asset] = str(path)
    if 'base_tag' in merged and merged['base_tag']['id'] in (0, 1) and 'tag_distance' in merged:
        raise ValueError('base tag ID 不能与夹爪测距标签 0/1 冲突')
    return merged


def kit_declaration_paths(name: str) -> list[Path]:
    """返回影响该套件配置身份的所有声明文件（kit.yaml 及所引用的 gripper.yaml）。"""
    kit_dir = KITS / validate_name(name)
    kit_yaml = kit_dir / 'kit.yaml'
    paths = [kit_yaml]
    if kit_yaml.is_file():
        profile = resolve_gripper_profile_path(read_yaml(kit_yaml), kit_dir)
        if profile is not None:
            paths.append(profile)
    return paths


def read_devices(bindings: dict) -> dict[str, dict]:
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError('devices 需要按完整序列号固定设备配置')
    devices = {}
    for serial, binding in bindings.items():
        registry.validate_id(serial)
        require_keys(
            binding,
            {'calibration', 'gripper', 'rear_calibration', 'intrinsics_source', 'rear_intrinsics_source',
             'base_tag_calibration', 'flange_camera_calibration'},
            {'calibration'},
            '设备配置',
        )
        devices[serial] = {field: registry.validate_id(value) for field, value in binding.items() if field != 'gripper'}
        if 'gripper' in binding:
            devices[serial]['gripper'] = gripper_paths(binding['gripper'])
    return devices


def validate_kit(declaration: dict, *, name: str | None = None, intrinsics_source: str | None = None) -> dict:
    """套件按镜头来源解析当前参数；已固定的历史记录保留原绑定。

    当前 kit 只接受按镜头的来源选择；固定版本与旧配置只在资产快照路径中读取。
    """
    require_keys(declaration, {'arms', 'description', 'gripper'} if name is not None
                 else {'id', 'arms', 'description', 'intrinsics_source'},
                 {'arms'} if name is not None else {'id', 'arms'}, '套件')
    identity = name if name is not None else declaration['id']
    validate_name(identity)
    if not isinstance(declaration.get('description', ''), str):
        raise ValueError('套件 description 必须为字符串')
    arms = declaration['arms']
    if not isinstance(arms, dict) or not arms or arms.keys() - set(ARMS):
        raise ValueError('套件至少配置一只手：left 或 right')
    if 'intrinsics_source' in declaration:
        calibration_assets.validate_intrinsics_source(declaration['intrinsics_source'])
    source = intrinsics_source or declaration.get('intrinsics_source')
    if source is not None:
        calibration_assets.validate_intrinsics_source(source)
    resolved = {}
    for arm, binding in arms.items():
        if name is not None:
            require_keys(binding, {'serial', 'intrinsics', 'gripper'}, {'serial'}, '当前 kit 设备')
            lenses = binding.get('intrinsics', {})
            require_keys(lenses, {'front', 'rear'}, set(), 'intrinsics')
            for value in lenses.values():
                calibration_assets.validate_intrinsics_source(value)
            camera = registry.current_camera(registry.validate_id(binding['serial']),
                front=source or lenses.get('front', 'measured'), rear=source or lenses.get('rear', 'factory'))
        else:
            # Frozen snapshots retain fixed identities and never select current assets.
            require_keys(binding, {'serial', 'calibration', 'gripper', 'rear_calibration',
                'intrinsics_source', 'rear_intrinsics_source', 'base_tag_calibration', 'flange_camera_calibration'},
                {'serial', 'calibration', 'gripper'}, '套件资产快照')
            camera = {field: registry.validate_id(value) for field, value in binding.items() if field != 'gripper'}
            for field in ('intrinsics_source', 'rear_intrinsics_source'):
                if field in camera:
                    calibration_assets.validate_intrinsics_source(camera[field])
        camera['gripper'] = resolve_arm_gripper(declaration, arm, KITS / name if name is not None else None)
        explicit_arm_flange = (
            name is not None
            and isinstance(binding.get('gripper'), dict)
            and binding['gripper'].get('flange_camera') is not None
        )
        if name is not None and explicit_arm_flange:
            fc_path = Path(camera['gripper']['flange_camera'])
            if fc_path.is_file():
                fc_doc = gripper_assets.read_flange_camera_geometry(fc_path)
                derived_from = fc_doc.get('derived_from')
                if isinstance(derived_from, dict):
                    fc_serial = fc_doc.get('camera_serial')
                    if fc_serial and fc_serial != camera['serial']:
                        raise ValueError(
                            f"套件 {name} {arm} 手引用的跨手派生外参 {fc_path.name} 序列号 {fc_serial} "
                            f"与相机 {camera['serial']} 不一致"
                        )
                    if derived_from.get('registry_version'):
                        current_fc = registry.current_flange_camera_version(camera['serial'])
                        if current_fc is not None and current_fc != derived_from['registry_version']:
                            raise ValueError(
                                f"套件 {name} {arm} 手引用的跨手派生外参 {fc_path.name} 基于旧版本 "
                                f"{derived_from['registry_version']}，落后于当前注册表版本 {current_fc}；"
                                f"请运行 ./umi-calib.sh install {current_fc} 自动同步刷新"
                            )
        elif name is not None and not explicit_arm_flange:
            fc_version = registry.current_flange_camera_version(camera['serial'])
            if fc_version is not None:
                gripper_assets.read_flange_camera_geometry(
                    registry.flange_camera_path(camera['serial'], fc_version)
                )
                camera['flange_camera_calibration'] = fc_version
                # 优先采用按序列号登记的不可变法兰外参（按相机–夹爪总成绑定，与逻辑左右手角色解耦）。
                camera['gripper'].pop('flange_camera', None)
        explicit_arm_base_tag_id = (
            name is not None
            and isinstance(binding.get('gripper'), dict)
            and isinstance(binding['gripper'].get('base_tag'), dict)
            and 'id' in binding['gripper']['base_tag']
        )
        if name is not None and 'base_tag' in camera['gripper'] and not camera['gripper']['base_tag'].get('extrinsic'):
            bt_version = registry.current_base_tag_version(camera['serial'])
            if bt_version is not None:
                bt_doc = gripper_assets.read_base_tag_extrinsic(registry.base_tag_path(camera['serial'], bt_version))
                bt_spec = camera['gripper']['base_tag']
                registered_tag_id = bt_doc.get('tag_id')
                if registered_tag_id != bt_spec['id']:
                    if explicit_arm_base_tag_id or registered_tag_id is None:
                        raise ValueError(
                            f"相机 {camera['serial']} 已登记 base_tag 外参的 tag_id={registered_tag_id} "
                            f"与套件 {arm} 手显式配置的 id={bt_spec['id']} 不一致；"
                            f"请核对贴纸 ID 或重新执行 umi-calib.sh base-tag --install"
                        )
                    if registered_tag_id in (0, 1) and 'tag_distance' in camera['gripper']:
                        raise ValueError('base tag ID 不能与夹爪测距标签 0/1 冲突')
                    # kit.yaml 未显式指定 base_tag.id 时，采用该物理夹爪已登记的贴纸 ID，与逻辑左右手解耦。
                    bt_spec = dict(bt_spec, id=registered_tag_id)
                    camera['gripper']['base_tag'] = bt_spec
                if (
                    'tag_size_mm' in bt_doc
                    and abs(float(bt_doc['tag_size_mm']) - float(bt_spec['size_mm'])) > 0.05
                ):
                    raise ValueError(
                        f"相机 {camera['serial']} 已登记 base_tag 外参的 tag_size_mm={bt_doc['tag_size_mm']} "
                        f"与套件配置 size_mm={bt_spec['size_mm']} 不一致"
                    )
                camera['base_tag_calibration'] = bt_version
        resolved[arm] = camera
    if len({camera['serial'] for camera in resolved.values()}) != len(resolved):
        raise ValueError('套件的左右手必须使用不同相机')
    tag_ids = [camera['gripper']['base_tag']['id'] for camera in resolved.values()
               if 'base_tag' in camera['gripper']]
    if len(tag_ids) != len(set(tag_ids)):
        raise ValueError('套件左右手 base tag ID 必须唯一')
    kit = dict(id=identity, arms=resolved)
    if declaration.get('description'):
        kit['description'] = declaration['description']
    return kit


def read_kit(name: str, *, intrinsics_source: str | None = None) -> dict:
    path = KITS / validate_name(name) / 'kit.yaml'
    return validate_kit(read_yaml(path), name=name, intrinsics_source=intrinsics_source)


@dataclass(frozen=True)
class KitSelection:
    kit: dict
    expected_arms: tuple[str, ...]
    intrinsics_source: str | None


def select_kit(declaration: dict, *, intrinsics_source: str | None = None) -> KitSelection:
    """执行与配置展示共用同一套来源优先级，不读取录像或创建批次。"""
    require_keys(declaration, BATCH_FIELDS, {'kit', 'arms'}, 'batch')
    validate_name(declaration['kit'])
    if 'map_version' in declaration:
        registry.validate_id(declaration['map_version'])
    if intrinsics_source is not None:
        calibration_assets.validate_intrinsics_source(intrinsics_source)
    kit = read_kit(declaration['kit'], intrinsics_source=intrinsics_source)
    expected_arms = read_arms(declaration['arms'], kit['arms'])
    for arm in expected_arms:
        arm_binding = kit['arms'][arm]
        if not arm_binding.get('flange_camera_calibration') and 'flange_camera' not in (arm_binding.get('gripper') or {}):
            raise ValueError(
                f"套件 {kit['id']} 的 {arm} 手未配置实测法兰外参（flange_camera）"
                f"（请执行 ./umi-calib.sh install <flange_camera.json> 登记到设备档案，"
                f"或在 kit.yaml / hardware/grippers/gripper.yaml 中配置）"
            )
    return KitSelection(kit, expected_arms, intrinsics_source)
