"""Resolve recordings without guessing when a stage has multiple candidates."""

from __future__ import annotations

import json
import math
from argparse import Namespace
from pathlib import Path
from typing import TYPE_CHECKING

from umi.calibration.models import (
    CalibrationInputs,
    CalibrationRequest,
    SegmentPaths,
    VerificationInputs,
    VerificationRequest,
)
from umi.calibration.pipeline import runtime
from umi.config import loader as config
from umi.devices import registry
from umi.infra.files import read_yaml
from umi.infra.paths import DEFAULT_GRIPPER_CONFIG

if TYPE_CHECKING:
    from umi.config.parameter_models import ReconstructionParameters


def discover_recordings(folder: Path, *, allow_e: bool = False) -> dict[str, Path | tuple[Path, Path]]:
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise ValueError(f"标定目录不存在或不是文件夹：{folder}")

    def videos(directory: Path) -> list[Path]:
        return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".insv")

    direct = videos(folder)
    stages = {k: folder / k for k in "ABCD"}
    e_dir = folder / "E"
    if any(p.exists() for p in stages.values()):
        if direct:
            raise ValueError("目录同时包含 .insv 和 A/B/C/D 子目录，请整理为一种布局。")
        result: dict[str, Path | tuple[Path, Path]] = {}
        for stage, directory in stages.items():
            candidates = videos(directory) if directory.is_dir() else []
            if stage == 'D' and folder.name == 'rear' and (not directory.is_dir() or not candidates):
                sibling_d = folder.resolve().parent / 'front' / 'D'
                if sibling_d.is_dir():
                    sibling_candidates = videos(sibling_d)
                    if len(sibling_candidates) != 1:
                        raise ValueError(
                            f"{sibling_d} 中有 {len(sibling_candidates)} 个 .insv，复用同级 D 段需要正好 1 个。"
                        )
                    result[stage] = sibling_candidates[0]
                    continue
                if not directory.is_dir():
                    raise ValueError(f"缺少 D 段文件夹：{directory}（也未找到可复用的同级 {sibling_d}）")
            if not directory.is_dir():
                raise ValueError(f"缺少 {stage} 段文件夹：{directory}")
            if len(candidates) != 1:
                raise ValueError(f"{directory} 中有 {len(candidates)} 个 .insv，{stage} 段需要正好 1 个。")
            result[stage] = candidates[0]
        if allow_e and e_dir.exists():
            if not e_dir.is_dir():
                raise ValueError(f"E 段必须是目录：{e_dir}")
            e_candidates = videos(e_dir)
            if e_candidates:
                if len(e_candidates) != 2:
                    raise ValueError(f"{e_dir} 中有 {len(e_candidates)} 个 .insv，E 段需要正好 2 个（本机与观测机双机对拍）。")
                result['E'] = (e_candidates[0], e_candidates[1])
        return result
    if e_dir.exists():
        raise ValueError("目录同时包含平铺 .insv 和 E/ 子目录，请整理为 A/B/C/D[/E] 子目录布局。")
    if len(direct) != 4:
        raise ValueError(f"{folder} 中有 {len(direct)} 个 .insv，需要正好 4 个，或建立 A/B/C/D 子目录，每个放 1 个 .insv。")
    return dict(zip("ABCD", direct))


def discover_dual_recording(session_dir: Path) -> Path | None:
    """Return the single dual-board .insv under ``session_dir/dual/``, or None if absent/empty."""
    dual_dir = Path(session_dir).expanduser() / 'dual'
    if not dual_dir.exists():
        return None
    if not dual_dir.is_dir():
        raise ValueError(f'dual 必须是目录：{dual_dir}')
    candidates = sorted(p for p in dual_dir.iterdir() if p.is_file() and p.suffix.lower() == '.insv')
    if not candidates:
        return None
    if len(candidates) > 1:
        raise ValueError(f'{dual_dir} 中有 {len(candidates)} 个 .insv，dual/ 只能放 1 个双板原片。')
    return candidates[0]


def load_default_base_tag_config(gripper_yaml: Path | None = None) -> tuple[tuple[int, ...], float]:
    """从 hardware/grippers/gripper.yaml 读取默认 base_tag 候选 ID 列表与黑框实测边长（mm）。"""
    path = Path(gripper_yaml) if gripper_yaml is not None else DEFAULT_GRIPPER_CONFIG
    if not path.is_file():
        raise ValueError(f'找不到夹爪硬件配置文件：{path}；请先配置或显式传入 --tag-id 与 --base-tag-size-mm')
    doc = read_yaml(path)
    bt = doc.get('base_tag') if isinstance(doc, dict) else None
    if not isinstance(bt, dict):
        raise ValueError(f'{path} 缺少 base_tag 配置节')
    raw_size = bt.get('size_mm')
    if type(raw_size) not in (int, float) or not math.isfinite(float(raw_size)) or float(raw_size) <= 0:
        raise ValueError(f'{path} 中 base_tag.size_mm 必须是有限正毫米数（实际为 {raw_size!r}）')
    size_mm = float(raw_size)
    ids: list[int] = []
    if isinstance(bt.get('ids'), dict):
        for value in bt['ids'].values():
            if type(value) is not int or not 0 <= value < 100:
                raise ValueError(f'{path} 中 base_tag.ids 必须为 0–99 之间的整数（实际为 {value!r}）')
            if value not in ids:
                ids.append(value)
    elif 'id' in bt:
        value = bt['id']
        if type(value) is not int or not 0 <= value < 100:
            raise ValueError(f'{path} 中 base_tag.id 必须为 0–99 之间的整数（实际为 {value!r}）')
        ids.append(value)
    if not ids:
        raise ValueError(f'{path} 中 base_tag 缺少候选标签 ID（ids 或 id）')
    return tuple(sorted(ids)), size_mm


def _prepare_base_tag_inputs(
    e_videos: tuple[Path, Path],
    *,
    camera_serial: str,
    request: CalibrationRequest,
) -> dict | None:
    from umi.calibration import base_tag as bt_module
    from umi.devices.calibration_assets import CalibrationError

    if request.lens != 'front':
        raise ValueError('E 段（base_tag 外参标定）仅用于 front 工作镜头目录，请移至 front/E/')
    v1, v2 = e_videos
    s1, s2 = registry.read_insv_serial(v1), registry.read_insv_serial(v2)
    if s1 == camera_serial and s2 != camera_serial:
        target_video, observer_video, observer_serial = v1, v2, s2
    elif s2 == camera_serial and s1 != camera_serial:
        target_video, observer_video, observer_serial = v2, v1, s1
    else:
        raise ValueError(
            f'E 段需要 1 个本机（{camera_serial}）原片和 1 个另一台观测相机原片；实际序列号为 {s1}、{s2}'
        )

    _, _, reversed_motion, (static_p95, moving_p95) = bt_module.identify_static_target_role(
        target_video, observer_video
    )
    if reversed_motion:
        raise ValueError(
            f'E 段疑似放反了左右手录像：本机 {camera_serial}（{target_video.name}）在运动'
            f'（角速度 P95={moving_p95:.1f}°/s），而观测机 {observer_serial}（{observer_video.name}）'
            f'静止（P95={static_p95:.1f}°/s）；这组视频应属于 {observer_serial} 的 front/E/'
        )

    try:
        observer_record = registry.get(observer_serial)
    except (registry.RegistryError, CalibrationError) as error:
        e_dir = target_video.parent
        runtime.console.write(
            f'观测相机 {observer_serial} 尚未安装 1920×1920 front 标定（{error}）；'
            f'本次自动跳过 E 段，先完成 A/B/C/D 标定。待 {observer_serial} 安装 1920 标定后，'
            f'执行：./umi-calib.sh base-tag {e_dir} --install',
            state='提醒',
        )
        return None
    observer_json = Path(observer_record['json'])
    observer_calib_id = observer_record['calibration_version']

    candidate_ids, size_mm = load_default_base_tag_config()
    tag_id = (
        candidate_ids[0]
        if len(candidate_ids) == 1
        else bt_module.detect_base_tag_id(observer_video, candidate_ids)
    )

    runtime.console.write(
        f'E 基座标签 = 目标 {camera_serial} (front) {target_video.name}'
        f' + 观测 {observer_serial} {observer_video.name}；ID={int(tag_id)} ({float(size_mm):g} mm，来自 gripper.yaml)'
    )
    return dict(
        target_video=target_video,
        observer_video=observer_video,
        observer_serial=observer_serial,
        observer_calibration=str(observer_json),
        observer_calibration_id=observer_calib_id,
        tag_id=int(tag_id),
        base_tag_size_mm=float(size_mm),
    )


_SEGMENT_LABELS = {'A': 'A 内参', 'B': 'B 外参', 'C': 'C 验证', 'D': 'D 重力'}
_DURATION_HINTS = {
    'A': (60.0, '偏长，建议 35–50 s'),
    'B': (60.0, '偏长，建议 35–50 s'),
    'C': (45.0, '偏长，建议 25–35 s，过长易尺度漂移'),
}


def _video_duration_s(path: Path) -> float | None:
    import av

    try:
        with av.open(str(path)) as container:
            if container.duration is not None and container.duration > 0:
                return float(container.duration) / float(av.time_base)
    except (av.FFmpegError, OSError, ValueError):
        return None
    return None


def prepare_inputs(request: CalibrationRequest) -> CalibrationInputs:
    """Find A/B/C/D[/E], read identity metadata only, and load the board dimensions."""
    if request.folder:
        found = discover_recordings(request.folder, allow_e=True)
        e_videos = found.pop('E', None)
        recordings = SegmentPaths(**{key.lower(): path for key, path in found.items()}, e=e_videos)
    else:
        recordings = request.recordings
    if recordings is None:
        raise ValueError('需要 A/B/C/D 四段录像。')
    if recordings.e is not None and request.lens != 'front':
        raise ValueError('E 段（基座标签外参标定）仅支持工作镜头 front 目录，请将 E/ 放入 front/ 下。')
    serials = {name: registry.read_insv_serial(path) for name, path in recordings.items()}
    if len(set(serials.values())) != 1:
        raise ValueError("四段录像不是同一台相机：" + "，".join(f"{name}={camera_serial}" for name, camera_serial in serials.items()))
    camera_serial = serials['C']
    lens_label = '工作镜头 front' if request.lens == 'front' else '环境镜头 rear'
    source_label = '工厂内参' if request.intrinsics_source == 'factory' else '实测 KB4'
    runtime.console.write(f'设备：{camera_serial} · {lens_label}（{source_label}）')
    folder_resolved = request.folder.expanduser().resolve() if request.folder else None
    for name, path in recordings.items():
        notes: list[str] = []
        duration_s = _video_duration_s(path)
        if duration_s is not None:
            notes.append(f'{duration_s:.1f} s')
            limit = _DURATION_HINTS.get(name)
            if limit is not None and duration_s > limit[0]:
                notes.append(limit[1])
        if name == 'D' and folder_resolved is not None and not path.resolve().is_relative_to(folder_resolved):
            notes.append('复用 ../front/D')
        suffix = f"（{'，'.join(notes)}）" if notes else ''
        runtime.console.write(f'{_SEGMENT_LABELS[name]} = {path.name}{suffix}')
    grid = load_board(request.tag_size_mm)
    base_tag_info = (
        _prepare_base_tag_inputs(recordings.e, camera_serial=camera_serial, request=request)
        if recordings.e is not None
        else None
    )
    return CalibrationInputs(recordings=recordings, camera_serial=camera_serial, grid=grid, base_tag=base_tag_info)


def recording_lens(folder: Path) -> str:
    """镜头身份由传入目录的末级名称明确指定，不搜索父目录或猜测。"""
    lens = folder.expanduser().name
    if lens not in ('front', 'rear'):
        raise ValueError('标定目录必须命名为 front（工作镜头）或 rear（环境镜头），并直接传入该目录')
    return lens


def expand_calibration_targets(folders: list[Path] | tuple[Path, ...]) -> list[Path]:
    """将传入的一个或多个目录展开为有序的 front/rear 镜头目录列表。

    * 末级为 front / rear：原样保留（兼容 --dry-run 与单镜头调用）；
    * 其他已存在目录：若包含 front/ 或 rear/ 子目录，则按 front → rear 顺序展开；
    * 其余情况直接报错，避免误把无关目录或 A/B/C/D 子目录当作输入。
    """
    if not folders:
        raise ValueError('需要至少一个 front/rear 目录，或包含 front/、rear/ 子目录的日期目录')
    targets: list[Path] = []
    seen: set[Path] = set()
    for raw in folders:
        folder = Path(raw).expanduser()
        if folder.name in ('front', 'rear'):
            key = folder.resolve()
            if key not in seen:
                seen.add(key)
                targets.append(folder)
            continue
        if folder.is_dir():
            children = [folder / lens for lens in ('front', 'rear') if (folder / lens).is_dir()]
            if children:
                for child in children:
                    key = child.resolve()
                    if key not in seen:
                        seen.add(key)
                        targets.append(child)
                continue
        raise ValueError('标定目录必须命名为 front（工作镜头）或 rear（环境镜头），或为包含 front/、rear/ 子目录的日期目录')
    return targets


def default_tag_size_mm(config_path: Path | None = None) -> float:
    """从 calibration.yaml（及可选专家覆盖）读取默认 AprilGrid 标签黑框边长（mm）。"""
    return float(config.load('calibration', config_path).values.board.tag_size_mm)


def parse_run_args(args: Namespace, *, folder: Path | None = None) -> CalibrationRequest:
    """从目录约定生成请求；此处不读取录像，供执行和配置预览共用。"""
    raw_folder = folder if folder is not None else getattr(args, 'folder', None)
    if raw_folder is None:
        folders = getattr(args, 'folders', None) or ()
        if not folders:
            raise ValueError('需要标定目录')
        raw_folder = folders[0]
    target = Path(raw_folder).expanduser()
    lens = recording_lens(target)
    tag_size_mm = float(args.tag_size_mm) if args.tag_size_mm is not None else default_tag_size_mm(args.config)
    return CalibrationRequest(
        folder=target, recordings=None, output=Path(args.out).expanduser() if getattr(args, 'out', None) else None,
        tag_size_mm=tag_size_mm, cores=getattr(args, 'cores', None),
        force=getattr(args, 'force', False), install=getattr(args, 'install', False),
        config=args.config, dry_run=getattr(args, 'dry_run', False),
        workers=getattr(args, 'workers', None),
        lens=lens,
        intrinsics_source=getattr(args, 'intrinsics_source', 'measured'),
    )


def parse_verify_args(args: Namespace) -> VerificationRequest:
    tag_size_mm = float(args.tag_size_mm) if args.tag_size_mm is not None else default_tag_size_mm(args.config)
    return VerificationRequest(
        video=Path(args.video).expanduser(), output=Path(args.out).expanduser() if getattr(args, 'out', None) else None,
        tag_size_mm=tag_size_mm, cores=getattr(args, 'cores', None), force=getattr(args, 'force', False),
        config=args.config, dry_run=getattr(args, 'dry_run', False),
        workers=getattr(args, 'workers', None),
        use_gripper_mask=getattr(args, 'use_gripper_mask', False),
    )


def load_board(tag_size_mm: float) -> dict:
    if not math.isfinite(tag_size_mm) or tag_size_mm <= 0:
        raise ValueError("标定板 tag 边长必须是有限正数（mm）")
    layout = _read_board_layout()
    # Basalt consumes only geometry; physical size belongs to this run, not the print preset.
    return {key: layout[key] for key in ('tagCols', 'tagRows', 'tagSpacing')} | {'tagSize': tag_size_mm / 1000.0}


def prepare_verification(request: VerificationRequest) -> VerificationInputs:
    """Resolve the video and calibration before touching any existing output."""
    video = request.video
    if not video.is_file():
        raise ValueError(f'找不到录像 {video}')
    camera_serial = registry.read_insv_serial(video)
    selected = registry.resolve_insv(video)
    name = f"档案 {selected['serial']} / {selected.get('calibration_version', selected['id'])}"
    return VerificationInputs(video, camera_serial, load_board(request.tag_size_mm), selected, name)


BOARD_JSON = runtime.REPO / "hardware/calibration_targets/aprilgrid.json"


def _read_board_layout() -> dict:
    layout = json.loads(BOARD_JSON.read_text(encoding='utf-8'))
    if not isinstance(layout, dict) or set(layout) != {'family', 'black_border_bits', 'tagCols', 'tagRows', 'tagSpacing'}:
        raise ValueError('板布局必须包含 family、black_border_bits、tagCols、tagRows、tagSpacing；默认边长由 calibration.yaml 的 board.tag_size_mm 指定')
    # These are compatibility constraints of the shipped Basalt and OpenCV detectors.
    if layout['family'] != 'tag36h11' or layout['black_border_bits'] != 2:
        raise ValueError('当前检测器仅支持 tag36h11、2 格黑边的 AprilGrid')
    if any(type(layout[key]) is not int or layout[key] <= 0 for key in ('tagCols', 'tagRows')):
        raise ValueError('标定板行列数必须是正整数')
    spacing = layout['tagSpacing']
    if type(spacing) not in (int, float) or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError('tagSpacing 必须是有限正数（标签间白色间隔 / 标签外黑框边长）')
    return layout


def board_layout_problems() -> list[str]:
    """Check the supported layout and the geometry recorded for each print asset."""
    try:
        reference = _read_board_layout()
    except (OSError, ValueError) as error:
        return [f"无法读取 {BOARD_JSON.name}：{error}"]
    problems = []
    presets = sorted((BOARD_JSON.parent / 'prints').glob('*_meta.json'))
    if not presets:
        return ['prints/ 中没有标定板打印记录']
    for path in presets:
        try:
            metadata = json.loads(path.read_text(encoding='utf-8'))
            layout = metadata['layout']
            if (metadata['family'] != reference['family'] or
                    metadata['black_border_bits'] != reference['black_border_bits'] or
                    layout['rows'] != reference['tagRows'] or layout['cols'] != reference['tagCols'] or
                    layout['spacing'] != reference['tagSpacing']):
                problems.append(f'{path.name} 与 {BOARD_JSON.name} 的标签编码、黑边、行列或间距不同，--tag-size-mm 无法覆盖')
            for name in metadata['files']:
                if Path(name).name != name or not (path.parent / name).is_file():
                    problems.append(f'{path.name} 引用的打印资产不存在或路径无效：{name}')
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(f"无法读取 {path.name}：{error}")
    return problems


def c_validation_parameters() -> ReconstructionParameters:
    """标定 C 段独立验证，不采用任务海报或海报尺度修正。"""
    from umi.config.reconstruction import load_reconstruction
    return load_reconstruction().with_overrides({
        'backends.scene_map.poster.tag_fusion_enabled': False,
        'backends.scene_map.poster.tag_mapping_enabled': False,
        'backends.scene_map.poster.tag_mapping_scale_enabled': False,
    })
