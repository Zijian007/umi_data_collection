"""umi-eval：从双板 X3 INSV 原片提取前镜头 AprilGrid 真值并评测重建后端光心精度。"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
import os
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from ruamel.yaml.error import YAMLError

from umi import evaluation
from umi.calibration.pipeline import inputs as calibration_inputs
from umi.calibration.pipeline.board_detection import GridDetector, detect_up
from umi.calibration.pipeline.recordings import LUMA_FORMATS, n_workers
from umi.calibration.solve import board_pnp
from umi.config import loader as config_loader
from umi.config import operational_settings as settings
from umi.core.arms import ARMS
from umi.core.frame import LENS_HALF, SRC_H, SRC_W, crop_xywh
from umi.devices import registry
from umi.infra import provenance
from umi.infra.cache import read_npz_cache, recompute, write_npz_cache
from umi.infra.files import read_yaml, write_json, write_yaml
from umi.infra.paths import ENVIRONMENT_POSTER_LAYOUT, KITS_ROOT, PROJECT_ROOT
from umi.infra.terminal import Console, display_path, format_duration
from umi.perception.poster import layout as poster_layout_loader
from umi.perception.video.decode import configure_decoder
from umi.scene import schedule as scene_schedule
from umi.scene.collection import kit as collection_kit
from umi.scene.collection.resolve import SceneOverrides
from umi.scene.errors import ITEM_FAILURES
from umi.scene.models import SceneExecutionOptions

BACKEND_CHOICES = ('poster_vio', 'poster_independent', 'poster_vio_front_map', 'auto', 'all')
ALL_BACKENDS = ('poster_vio', 'poster_independent', 'poster_vio_front_map')
_MINIMUM_REFERENCE_FRAMES = 12


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='umi-eval.sh',
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            '示例：\n'
            '  ./umi-eval.sh VID_20261128_160534_00_005.insv\n'
            '  ./umi-eval.sh VID_20261128_160534_00_005.insv --backend all\n'
            '  ./umi-eval.sh VID_20261128_160534_00_005.insv --front-map\n'
        ),
    )
    parser.add_argument('video', type=Path, help='双板 X3 3840×1920 INSV 原片（工作镜头看 AprilGrid，环境镜头看海报）')
    parser.add_argument(
        '--backend',
        nargs='+',
        choices=BACKEND_CHOICES,
        default=['poster_vio'],
        help='待评测后端（可多选或传 all），默认 poster_vio',
    )
    parser.add_argument('--front-map', action='store_true', help='将待测列表中的 poster_vio 切换为开启前图融合')
    parser.add_argument('--kit', help='指定 hardware/kits/ 下的套件名称；省略时按相机序列号自动匹配')
    parser.add_argument('--arm', choices=ARMS, help='指定使用手（left/right）；省略时按相机序列号自动匹配')
    parser.add_argument('--poster-layout', type=Path, help='环境海报布局 JSON 路径，默认项目海报')
    parser.add_argument('--tag-size-mm', type=float, default=24.0, help='AprilGrid 单个标签黑框边长（mm），默认 %(default)g')
    parser.add_argument('--reference', type=Path, help='已有前镜头 AprilGrid PnP 参考文件（.npz / .jsonl），跳过提取')
    parser.add_argument('--ref-hz', type=float, default=10.0, help='自动提取参考真值的采样频率（Hz），默认 %(default)g')
    parser.add_argument('--align-window-s', type=float, default=5.0, help='前段刚体对齐窗口（秒），默认 %(default)g')
    parser.add_argument('--out', type=Path, help='评测输出目录，默认 umi_traj_out/dualboard_eval_<录像名>')
    parser.add_argument('--cores', default='', help='限制重建子进程可用 CPU，例如 0-7')
    parser.add_argument('--workers', type=int, help='前镜头 AprilGrid 检测线程数，须为正整数')
    parser.add_argument('--expert-config', type=Path, help='额外专家 YAML 覆盖配置')
    parser.add_argument('--force', action='store_true', help='强制重跑重建后端（仍可复用参考真值）')
    parser.add_argument('--force-reference', action='store_true', help='强制重新提取前镜头 AprilGrid 参考真值')
    parser.add_argument('--dry-run', action='store_true', help='只校验输入与评测计划，不解码视频或运行重建')
    parser.add_argument('--json', action='store_true', help='仅向 stdout 输出结构化 JSON 评测报告')
    return parser


def _resolve_variants(backends: list[str], front_map: bool) -> tuple[str, ...]:
    expanded: list[str] = []
    for name in backends:
        if name == 'all':
            expanded.extend(ALL_BACKENDS)
        elif front_map and name == 'poster_vio':
            expanded.append('poster_vio_front_map')
        else:
            expanded.append(name)
    if front_map:
        expanded = ['poster_vio_front_map' if name == 'poster_vio' else name for name in expanded]
    return tuple(dict.fromkeys(expanded))


def _resolve_kit_and_arm(
    serial: str,
    *,
    kit_name: str | None = None,
    arm_name: str | None = None,
    kits_root: Path = KITS_ROOT,
) -> dict:
    """按相机序列号从套件目录定位唯一套件、手别与前镜头标定。"""
    if not kits_root.is_dir():
        raise ValueError(f'套件目录不存在：{kits_root}')
    candidates: list[tuple[str, str, str]] = []
    for directory in sorted(kits_root.iterdir()):
        yaml_path = directory / 'kit.yaml'
        if not directory.is_dir() or not yaml_path.is_file():
            continue
        if kit_name is not None and directory.name != kit_name:
            continue
        try:
            declaration = read_yaml(yaml_path)
        except Exception:
            if kit_name is not None:
                raise
            continue
        arms = declaration.get('arms') if isinstance(declaration, dict) else None
        if not isinstance(arms, dict):
            continue
        for arm, binding in arms.items():
            if arm_name is not None and arm != arm_name:
                continue
            if isinstance(binding, dict) and binding.get('serial') == serial:
                rear_source = (binding.get('intrinsics') or {}).get('rear', 'factory')
                candidates.append((directory.name, arm, rear_source))

    if not candidates:
        scope = f'套件 {kit_name}' if kit_name else 'hardware/kits'
        arm_hint = f'（{arm_name} 手）' if arm_name else ''
        raise ValueError(f'在 {scope} 中未找到相机 {serial}{arm_hint} 的绑定；请检查 kit.yaml 或显式传 --kit/--arm')

    if len(candidates) > 1:
        measured_rear = [item for item in candidates if item[2] == 'measured']
        if len(measured_rear) == 1:
            candidates = measured_rear
        else:
            options = '、'.join(f'{item[0]}/{item[1]} (rear:{item[2]})' for item in candidates)
            raise ValueError(f'相机 {serial} 匹配到多个套件/手配置：{options}；请使用 --kit 或 --arm 指定')

    chosen_kit, chosen_arm, _ = candidates[0]
    kit_data = collection_kit.read_kit(chosen_kit)
    arm_binding = kit_data['arms'][chosen_arm]
    front_record = registry.get(serial, calibration=arm_binding['calibration'], allow_retired=True)
    return dict(
        serial=serial,
        kit=chosen_kit,
        arm=chosen_arm,
        front_calibration=Path(front_record['json']),
        front_calibration_version=arm_binding['calibration'],
        intrinsics_source=arm_binding.get('intrinsics_source', 'measured'),
        rear_intrinsics_source=arm_binding.get('rear_intrinsics_source', 'factory'),
        rear_calibration_version=arm_binding.get('rear_calibration'),
    )


def _decode_and_solve_reference_frames(
    video: Path,
    kb4: tuple[float, ...],
    pts3d: dict,
    board,
    *,
    ref_hz: float,
    workers: int,
) -> list[tuple[int, float, np.ndarray, int, float]]:
    import av

    crop_x, crop_y, crop_w, crop_h = crop_xywh(LENS_HALF['front'])
    tls = threading.local()

    def _solve_frame(sample: tuple[int, float, np.ndarray]):
        frame_idx, t_video_s, gray = sample
        if not hasattr(tls, 'detector'):
            tls.detector = GridDetector()
        dets = detect_up(gray, tls.detector, up=board.detection_upscale)
        if sum(tag_id in pts3d for tag_id in dets) < board.minimum_reference_tags:
            return None
        solved = board_pnp.pnp_from_detections(dets, kb4, pts3d, parameters=board)
        if solved is None or solved['n_tags'] < board.minimum_reference_tags:
            return None
        return frame_idx, t_video_s, solved['T_bc'], solved['n_tags'], solved['reproj_deg_med']

    rows = []
    with av.open(str(video)) as container, ThreadPoolExecutor(max_workers=workers) as pool:
        stream = container.streams.video[0]
        if (stream.width, stream.height) != (SRC_W, SRC_H):
            raise ValueError(f'双板评测需要 {SRC_W}×{SRC_H} 原片，当前为 {stream.width}×{stream.height}：{video}')
        configure_decoder(stream)
        fps = float(stream.average_rate or 0)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f'无法确定视频帧率：{video}')
        time_base = float(stream.time_base)
        step = max(1, round(fps / ref_hz))
        pending: deque = deque()
        for idx, frame in enumerate(container.decode(stream)):
            if idx % step:
                continue
            if frame.format.name not in LUMA_FORMATS or frame.pts is None:
                raise ValueError(f'{video.name} 像素格式 {frame.format.name} 或时间戳不受支持')
            plane = frame.planes[0]
            luma = np.frombuffer(plane, np.uint8).reshape(plane.height, plane.line_size)
            front_gray = luma[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w].copy()
            t_video_s = float(frame.pts * time_base)
            pending.append(pool.submit(_solve_frame, (idx, t_video_s, front_gray)))
            if len(pending) >= workers * 2:
                result = pending.popleft().result()
                if result is not None:
                    rows.append(result)
        for job in pending:
            result = job.result()
            if result is not None:
                rows.append(result)
    rows.sort(key=lambda item: item[0])
    return rows


def _extract_board_reference(
    video: Path,
    front_calibration: Path,
    *,
    out_dir: Path,
    tag_size_mm: float,
    ref_hz: float,
    workers: int,
    force_reference: bool,
    console: Console,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """提取或复用前镜头 AprilGrid PnP 参考轨迹 `(times_s, T_board_camera, metadata)`。"""
    grid = calibration_inputs.load_board(tag_size_mm)
    board = config_loader.load('calibration').values.board
    kb4 = board_pnp.read_kb4(front_calibration)
    pts3d = board_pnp.grid_points_3d(grid)
    cache_path = out_dir / 'board_reference.npz'
    marker_path = out_dir / 'board_reference.json'
    identity = dict(
        version=1,
        video_sha256=provenance.file_hash(video),
        front_kb4=list(kb4),
        grid=grid,
        board=asdict(board),
        ref_hz=float(ref_hz),
        opencv=cv2.__version__,
    )

    with recompute(force_reference):
        cached = read_npz_cache(cache_path, marker_path, identity)
    if cached is not None:
        arrays, digest = cached
        times = np.asarray(arrays['times'], dtype=float)
        poses = np.asarray(arrays['T_board_camera'], dtype=float)
        console.write(f'复用 AprilGrid 参考真值：{len(times)} 帧（{display_path(cache_path)}）', state='复用')
        return times, poses, dict(
            source='extracted_cached',
            path=str(cache_path),
            sha256=digest,
            frames=int(len(times)),
            ref_hz=float(ref_hz),
            tag_size_mm=float(tag_size_mm),
            reproj_deg_median=float(np.median(arrays['reproj_deg_med'])) if 'reproj_deg_med' in arrays else None,
        )

    console.write(f'开始提取前镜头 AprilGrid 参考真值 · {ref_hz:g} Hz · 线程 {workers}', state='开始')
    started = time.monotonic()
    rows = _decode_and_solve_reference_frames(video, kb4, pts3d, board, ref_hz=ref_hz, workers=workers)
    if len(rows) < _MINIMUM_REFERENCE_FRAMES:
        raise ValueError(
            f'{video.name} 有效前镜头 AprilGrid 参考帧不足（仅 {len(rows)} 帧，至少需要 {_MINIMUM_REFERENCE_FRAMES} 帧）'
        )
    times = np.array([row[1] for row in rows], dtype=float)
    if np.any(np.diff(times) <= 0):
        raise ValueError(f'{video.name} 提取的参考时间戳未严格递增')
    poses = np.stack([row[2] for row in rows]).astype(float)
    n_tags = np.array([row[3] for row in rows], dtype=np.int32)
    reproj_med = np.array([row[4] for row in rows], dtype=float)

    out_dir.mkdir(parents=True, exist_ok=True)
    digest = write_npz_cache(
        cache_path,
        marker_path,
        identity,
        times=times,
        T_board_camera=poses,
        n_tags=n_tags,
        reproj_deg_med=reproj_med,
    )
    console.write(
        f'AprilGrid 参考提取完成：{len(times)} 帧 · 中位重投影 {np.median(reproj_med):.2f}° · '
        f'{format_duration(time.monotonic() - started)}',
        state='完成',
    )
    return times, poses, dict(
        source='extracted',
        path=str(cache_path),
        sha256=digest,
        frames=int(len(times)),
        ref_hz=float(ref_hz),
        tag_size_mm=float(tag_size_mm),
        reproj_deg_median=float(np.median(reproj_med)),
    )


def _link_or_copy_recording(video: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        if not target.is_symlink():
            src_stat, dst_stat = video.stat(), target.stat()
            if (src_stat.st_dev, src_stat.st_ino) == (dst_stat.st_dev, dst_stat.st_ino):
                return
        target.unlink()
    try:
        os.link(video, target)
    except OSError:
        shutil.copy2(video, target)


def _prepare_variant_batch(
    variant: str,
    video: Path,
    *,
    out_dir: Path,
    kit_name: str,
    arm: str,
    layout_path: Path,
    expert_config: Path | None,
) -> tuple[Path, SceneOverrides | None]:
    variant_dir = out_dir / 'runs' / variant
    batch_dir = variant_dir / 'eval_batch'
    batch_dir.mkdir(parents=True, exist_ok=True)
    backend_mode = 'poster_vio' if variant == 'poster_vio_front_map' else variant
    collection = dict(
        schema_version=2,
        capture=dict(kit=kit_name, arms=[arm]),
        processing=dict(
            backend=dict(mode=backend_mode, poster_vio=dict(base_tag=False)),
            poster=dict(layout=str(layout_path), detection=True),
        ),
    )
    write_yaml(batch_dir / 'collection.yaml', collection)
    _link_or_copy_recording(video, batch_dir / 'take_001' / arm / video.name)

    overrides: SceneOverrides | None = None
    if variant == 'poster_vio_front_map' or expert_config is not None:
        overlay = read_yaml(expert_config) if expert_config is not None else {}
        if variant == 'poster_vio_front_map':
            overlay = config_loader.merge_dict_trees(
                overlay, {'backends': {'poster_vio': {'front_map': {'enabled': True}}}}
            )
        override_path = variant_dir / 'expert_config.yaml'
        write_yaml(override_path, overlay)
        overrides = SceneOverrides.load(override_path)
    return batch_dir, overrides


def _run_variant(
    variant: str,
    video: Path,
    *,
    out_dir: Path,
    kit_name: str,
    arm: str,
    layout_path: Path,
    expert_config: Path | None,
    force: bool,
    cores: str,
    console: Console,
) -> tuple[dict, tuple[np.ndarray, np.ndarray] | None]:
    console.section(f'评测后端 · {variant}')
    batch_dir, overrides = _prepare_variant_batch(
        variant,
        video,
        out_dir=out_dir,
        kit_name=kit_name,
        arm=arm,
        layout_path=layout_path,
        expert_config=expert_config,
    )
    started = time.monotonic()
    summaries = scene_schedule.run(
        [batch_dir],
        options=SceneExecutionOptions(
            jobs=1,
            force=force,
            cores=cores,
            check_recordings=True,
            overrides=overrides,
        ),
    )
    elapsed_s = round(time.monotonic() - started, 3)
    entry = summaries[0] if summaries else dict(status='failed', error='未返回任务结果')
    record = dict(
        variant=variant,
        batch=str(batch_dir),
        elapsed_s=elapsed_s,
        scene_status=entry.get('status'),
    )
    if entry.get('status') not in ('ok', 'skipped'):
        record['status'] = 'failed'
        record['error'] = entry.get('error') or f"任务状态异常：{entry.get('status')}"
        console.write(record['error'], recording=variant, state='失败')
        return record, None

    try:
        video_times, camera_poses, metadata = evaluation.load_published_camera_trajectory(
            batch_dir / 'take_001', arm
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        record['status'] = 'failed'
        record['error'] = f'读取发布轨迹失败：{error}'
        console.write(record['error'], recording=variant, state='失败')
        return record, None

    record.update(
        status='ok',
        backend=metadata['backend'],
        result=metadata['result'],
        frame_id=metadata['frame_id'],
        front_calibration_sha256=metadata['front_calibration_sha256'],
    )
    return record, (video_times, camera_poses)


def _format_table(report: dict) -> str:
    video = Path(report['video']['path']).name
    selection = report['selection']
    reference = report['reference']
    lines = [
        f"双板精度评测：{video} · 套件 {selection['kit']}（{selection['arm']} 手 · {selection['serial']}）",
        f"参考真值：{reference['frames']} 帧 · 共同评分参考帧 {report['common_reference_frames']} 帧 · 对齐窗口 {report['align_window_s']:g}s",
        '',
        '后端变体              | 实际后端            | 评分帧 | RMSE(mm) |  P95(mm) |  Max(mm) | RotRMSE(°) | SE3(mm) | Sim3(mm) | Scale  | 耗时',
        '----------------------+---------------------+--------+----------+----------+----------+------------+---------+----------+--------+-------',
    ]
    for variant, run in report['runs'].items():
        duration = format_duration(run['elapsed_s'])
        if run['status'] != 'ok':
            lines.append(f"{variant:<21} | {'失败':<19} |    —   |     —    |     —    |     —    |     —      |    —    |     —    |   —    | {duration}  ({run.get('error', '')})")
            continue
        accuracy = run['accuracy']
        pos = accuracy['optical_center_mm']
        rot = accuracy['rotation_deg']
        full = accuracy['full_sequence']
        lines.append(
            f"{variant:<21} | {run['backend']:<19} | {accuracy['scoring_frames']:>6d} | "
            f"{pos['rmse']:>8.2f} | {pos['p95']:>8.2f} | {pos['maximum']:>8.2f} | "
            f"{rot['rmse']:>10.3f} | {full['se3_rmse_mm']:>7.2f} | {full['sim3_rmse_mm']:>8.2f} | "
            f"{full['scale_ref_over_pred']:>6.4f} | {duration}"
        )
    lines.append('')
    lines.append(f"完整报告：{display_path(report['report_path'])}")
    return '\n'.join(lines)


def _validate_inputs(args: argparse.Namespace) -> dict:
    video = args.video.expanduser().resolve()
    if not video.is_file():
        raise ValueError(f'找不到录像文件：{video}')
    for value, flag in (
        (args.tag_size_mm, '--tag-size-mm'),
        (args.ref_hz, '--ref-hz'),
        (args.align_window_s, '--align-window-s'),
    ):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'{flag} 必须是有限正数')
    if args.workers is not None and args.workers < 1:
        raise ValueError('--workers 必须为正整数')

    layout_path = (args.poster_layout or ENVIRONMENT_POSTER_LAYOUT).expanduser().resolve()
    poster_layout_loader.load(layout_path)

    reference_path: Path | None = None
    if args.reference is not None:
        reference_path = args.reference.expanduser().resolve()
        if not reference_path.is_file():
            raise ValueError(f'找不到参考文件：{reference_path}')
        if reference_path.suffix.lower() not in ('.npz', '.jsonl'):
            raise ValueError(f'参考文件仅支持 .npz / .jsonl：{reference_path}')

    expert_config: Path | None = None
    if args.expert_config is not None:
        expert_config = args.expert_config.expanduser().resolve()
        if not expert_config.is_file():
            raise ValueError(f'找不到专家配置文件：{expert_config}')
        read_yaml(expert_config)

    variants = _resolve_variants(args.backend, args.front_map)
    serial = registry.read_insv_serial(video)
    selection = _resolve_kit_and_arm(serial, kit_name=args.kit, arm_name=args.arm)
    out_dir = (args.out or (PROJECT_ROOT / 'umi_traj_out' / f'dualboard_eval_{video.stem}')).expanduser().resolve()
    return dict(
        video=video,
        layout_path=layout_path,
        reference_path=reference_path,
        expert_config=expert_config,
        variants=variants,
        selection=selection,
        out_dir=out_dir,
    )


def _serialize_selection(selection: dict) -> dict:
    return {k: str(v) if isinstance(v, Path) else v for k, v in selection.items()}


def _emit_dry_run(args: argparse.Namespace, plan: dict, console: Console) -> None:
    video: Path = plan['video']
    selection: dict = plan['selection']
    out_dir: Path = plan['out_dir']
    variants: tuple[str, ...] = plan['variants']
    preview = dict(
        mode='dry_run',
        video=str(video),
        selection=_serialize_selection(selection),
        variants=list(variants),
        poster_layout=str(plan['layout_path']),
        reference=str(plan['reference_path']) if plan['reference_path'] else f'auto_extract@{args.ref_hz:g}Hz',
        out=str(out_dir),
    )
    if args.json:
        print(json.dumps(preview, ensure_ascii=False, indent=2))
    else:
        console.write(
            f"{video.name} · 套件 {selection['kit']}（{selection['arm']} 手 · {selection['serial']}）· "
            f"后端 {'、'.join(variants)} · 输出 {display_path(out_dir)}",
            state='预览',
        )


def _load_or_extract_reference(
    args: argparse.Namespace, plan: dict, workers: int, console: Console
) -> tuple[np.ndarray, np.ndarray, dict]:
    if plan['reference_path'] is not None:
        ref_times, ref_poses = evaluation.read_board_reference(plan['reference_path'])
        reference_meta = dict(
            source='provided',
            path=str(plan['reference_path']),
            sha256=provenance.file_hash(plan['reference_path']),
            frames=int(len(ref_times)),
        )
        console.write(
            f"使用指定 AprilGrid 参考：{len(ref_times)} 帧（{display_path(plan['reference_path'])}）",
            state='输入就绪',
        )
        return ref_times, ref_poses, reference_meta
    return _extract_board_reference(
        plan['video'],
        plan['selection']['front_calibration'],
        out_dir=plan['out_dir'],
        tag_size_mm=args.tag_size_mm,
        ref_hz=args.ref_hz,
        workers=workers,
        force_reference=args.force_reference,
        console=console,
    )


def _score_trials(
    trials: list[tuple[dict, tuple[np.ndarray, np.ndarray] | None]],
    ref_times: np.ndarray,
    ref_poses: np.ndarray,
    *,
    align_window_s: float,
    console: Console,
) -> tuple[dict[str, dict], int]:
    common = np.ones(len(ref_times), dtype=bool)
    for _, trajectory in trials:
        if trajectory is not None:
            v_times = trajectory[0]
            common &= (ref_times >= v_times[0] - 1e-9) & (ref_times <= v_times[-1] + 1e-9)
    common_frames = int(np.count_nonzero(common))

    runs_report: dict[str, dict] = {}
    for record, trajectory in trials:
        if trajectory is not None:
            try:
                record['accuracy'] = evaluation.score_optical_center_trajectory(
                    ref_times[common],
                    ref_poses[common],
                    trajectory[0],
                    trajectory[1],
                    align_window_s=align_window_s,
                )
            except ValueError as error:
                record['status'] = 'failed'
                record['error'] = f'轨迹评分失败：{error}'
                console.write(record['error'], recording=record['variant'], state='失败')
        runs_report[record['variant']] = record
    return runs_report, common_frames


def _run(args: argparse.Namespace, console: Console) -> int:
    plan = _validate_inputs(args)
    if args.dry_run:
        _emit_dry_run(args, plan, console)
        return 0

    video: Path = plan['video']
    selection: dict = plan['selection']
    out_dir: Path = plan['out_dir']
    variants: tuple[str, ...] = plan['variants']
    resources = settings.execution_report(cores=args.cores, jobs=1)['resources']
    cv2.setNumThreads(resources['opencv_threads'])
    workers = n_workers(args.workers)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_times, ref_poses, reference_meta = _load_or_extract_reference(args, plan, workers, console)
    trials = [
        _run_variant(
            variant,
            video,
            out_dir=out_dir,
            kit_name=selection['kit'],
            arm=selection['arm'],
            layout_path=plan['layout_path'],
            expert_config=plan['expert_config'],
            force=args.force,
            cores=args.cores,
            console=console,
        )
        for variant in variants
    ]
    runs_report, common_frames = _score_trials(
        trials, ref_times, ref_poses, align_window_s=args.align_window_s, console=console
    )

    report_path = out_dir / 'accuracy.json'
    report = dict(
        kind='umi_dualboard_evaluation',
        schema_version=1,
        video=dict(path=str(video), sha256=provenance.file_hash(video)),
        selection=_serialize_selection(selection),
        poster_layout=str(plan['layout_path']),
        reference=reference_meta,
        common_reference_frames=common_frames,
        align_window_s=float(args.align_window_s),
        report_path=str(report_path),
        runs=runs_report,
    )
    write_json(report_path, report)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(_format_table(report))

    return int(any(run['status'] != 'ok' for run in runs_report.values()))


def main(argv: list[str] | None = None) -> int:
    console = Console('评测')
    args = build_parser().parse_args(argv)
    try:
        return _run(args, console)
    except (*ITEM_FAILURES, YAMLError, registry.RegistryError) as error:
        console.write(str(error), state='失败')
        return 2
    except KeyboardInterrupt:
        console.write('双板精度评测已中断', state='中断')
        return 130


if __name__ == '__main__':
    raise SystemExit(main())
