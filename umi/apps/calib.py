"""umi-calib：工作镜头和环境镜头的 A/B/C/D 标定、验收与设备管理。"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from ruamel.yaml.error import YAMLError

from umi.calibration import devices, workflow
from umi.calibration.pipeline import inputs, recordings, runtime
from umi.config import operational_settings as settings
from umi.infra.execution import available_cpu_count
from umi.infra.terminal import grouped_help


def main(argv: list[str] | None = None, *, prepare_environment: bool = False, parallel: bool = True) -> int:
    """Parse arguments and call each command's owning module explicitly."""
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)
    try:
        run_targets = inputs.expand_calibration_targets(args.folders) if args.cmd == 'run' else None
        if args.cmd == 'run' and run_targets is not None and len(run_targets) > 1 and args.out is not None:
            raise ValueError('--out 仅支持单个 front/rear 目录，批跑多镜头或多相机目录请省略 --out')
        run_request = inputs.parse_run_args(args, folder=run_targets[0]) if (args.cmd == 'run' and run_targets is not None and len(run_targets) == 1) else None
        if args.cmd in ('run', 'verify', 'base-tag'):
            if args.tag_size_mm is not None and (not math.isfinite(args.tag_size_mm) or args.tag_size_mm <= 0):
                raise ValueError('--tag-size-mm 必须是标定板标签的正的有限毫米边长')
        if args.cmd in ('run', 'verify'):
            settings.current('runtime')
            startup_summary = settings.summary(calibration=True)
        if args.cmd in ('joint', 'base-tag'):
            if args.workers is not None and args.workers < 1:
                raise ValueError('--workers 必须为正整数')
        if args.cmd in ('run', 'joint', 'precheck'):
            rear_size = getattr(args, 'rear_tag_size_mm', None)
            if rear_size is not None and (not math.isfinite(rear_size) or rear_size <= 0):
                raise ValueError('--rear-tag-size-mm 必须是后板标签的正的有限毫米边长')
        if prepare_environment:
            if args.cmd == 'run' and not args.dry_run:
                runtime.use_calibration_environment(arguments, install_missing=True)
            elif args.cmd in ('check', 'precheck'):
                runtime.use_calibration_environment(arguments, install_missing=False)
    except (OSError, ValueError, RuntimeError, YAMLError) as error:
        runtime.console.write(str(error), state='失败')
        return 2
    except KeyboardInterrupt:
        runtime.console.write('标定环境准备已中断', state='中断')
        return 130
    if args.cmd in ('run', 'verify'):
        runtime.console.write(startup_summary)
    if args.cmd == 'joint':
        return _run_joint_calibration(args)
    if args.cmd == 'base-tag':
        return _run_base_tag_calibration(args)
    if args.cmd == 'precheck':
        return _run_precheck(args)
    if args.cmd == 'run':
        if run_request is not None:
            return workflow.run(run_request)
        return _run_batch_calibration(args, run_targets, parallel=parallel)
    if args.cmd == "verify":
        return workflow.verify(inputs.parse_verify_args(args))
    if args.cmd == "recheck":
        return workflow.recheck(args.out, args.config)
    if args.cmd == "install":
        if args.serial is not None:
            return devices.install(Path(args.asset), camera_serial=args.serial)
        return devices.install(Path(args.asset))
    if args.cmd == "devices":
        return devices.list_devices(kit=args.kit, json_output=args.json_output, show_all=args.show_all)
    if args.cmd == "uninstall":
        return devices.uninstall(args.serials)
    if args.cmd == "check":
        problems = inputs.board_layout_problems()
        for problem in problems:
            runtime.console.write(problem, state='失败')
        return runtime.check() or int(bool(problems))
    parser.print_help()
    return 2


def _run_joint_calibration(args: argparse.Namespace) -> int:
    from av.error import FFmpegError
    from cv2 import error as OpenCVError

    from umi.calibration import joint

    try:
        return joint.run(args)
    except (OSError, ValueError, RuntimeError, KeyError, FFmpegError, OpenCVError, YAMLError) as error:
        runtime.console.write(str(error), state='失败')
        return 2
    except KeyboardInterrupt:
        runtime.console.write('联合标定已中断', state='中断')
        return 130


def _run_base_tag_calibration(args: argparse.Namespace) -> int:
    from av.error import FFmpegError
    from cv2 import error as OpenCVError

    from umi.calibration import base_tag

    try:
        return base_tag.run(args)
    except (OSError, ValueError, RuntimeError, KeyError, FFmpegError, OpenCVError, YAMLError) as error:
        runtime.console.write(str(error), state='失败')
        return 2
    except KeyboardInterrupt:
        runtime.console.write('基座标签标定已中断', state='中断')
        return 130


def _needs_deferred_base_tag(front_dir: Path, request) -> Path | None:
    """Return front/E path if E/ has recordings and was skipped during the first pass (e.g. observer not yet installed)."""
    e_dir = front_dir / 'E'
    if not e_dir.is_dir() or not any(p.is_file() and p.suffix.lower() == '.insv' for p in e_dir.iterdir()):
        return None
    from umi.calibration import result_io
    from umi.calibration.models import Step

    output_dir = request.output_directory
    if not output_dir.is_dir():
        return None
    try:
        doc = result_io.read(output_dir)
    except (OSError, ValueError):
        return None
    if Step.BASE_TAG in (doc.get('measurements') or {}):
        return None
    return e_dir


def _format_cpu_ranges(cpus: list[int]) -> str:
    """Format sorted CPU indices into compact range syntax accepted by --cores."""
    ranges: list[str] = []
    start = prev = cpus[0]
    for cpu in cpus[1:]:
        if cpu == prev + 1:
            prev = cpu
        else:
            ranges.append(f'{start}-{prev}' if start != prev else str(start))
            start = prev = cpu
    ranges.append(f'{start}-{prev}' if start != prev else str(start))
    return ','.join(ranges)


def _split_paired_cores(requested_cores: str | None) -> tuple[str | None, str | None]:
    """Split available CPUs into two disjoint halves for isolated front/rear subprocesses."""
    if requested_cores:
        cpus = sorted({cpu for group in settings.cpu_ranges(requested_cores) for cpu in group})
    elif hasattr(os, 'sched_getaffinity'):
        cpus = sorted(os.sched_getaffinity(0))
    else:
        return requested_cores, requested_cores
    if len(cpus) < 4:
        return requested_cores, requested_cores
    mid = len(cpus) // 2
    return _format_cpu_ranges(cpus[:mid]), _format_cpu_ranges(cpus[mid:])


def _run_lens_worker(request, defer_install: bool) -> int:
    return workflow.run(request, defer_install=defer_install)


def _paired_lens_workers(requested: int | None) -> int:
    """Split CPU thread budget cleanly across concurrent front + rear calibrations."""
    if requested is not None:
        return max(1, int(requested) // 2)
    available = available_cpu_count(default=8)
    budget = recordings.n_workers(None)
    return max(1, min(budget, max(4, available // 2)))


def _run_paired_lens_sessions(
    args: argparse.Namespace,
    front_targets: list[Path],
    rear_by_session: dict[Path, Path],
    paired_sessions: set[Path],
    *,
    parallel: bool,
    front_requests: dict[Path, object],
    rear_requests: dict[Path, object],
    outcomes: list[tuple[str, int]],
    failed_sessions: set[Path],
) -> None:
    if not paired_sessions or args.dry_run:
        return
    per_lens_workers = _paired_lens_workers(getattr(args, 'workers', None))
    front_cores, rear_cores = _split_paired_cores(getattr(args, 'cores', None)) if parallel else (None, None)
    for front_target in front_targets:
        session = front_target.expanduser().resolve().parent
        if session not in paired_sessions:
            continue
        rear_target = rear_by_session[session]
        front_req = replace(
            inputs.parse_run_args(args, folder=front_target),
            workers=per_lens_workers,
            **({'cores': front_cores} if front_cores is not None else {}),
        )
        rear_req = replace(
            inputs.parse_run_args(args, folder=rear_target),
            workers=per_lens_workers,
            **({'cores': rear_cores} if rear_cores is not None else {}),
        )
        front_requests[session] = front_req
        rear_requests[session] = rear_req
        core_hint = f'，核隔离 {front_cores} | {rear_cores}' if front_cores and rear_cores else ''
        runtime.console.write(
            f'并行批跑双镜头：{session.parent.name}/{session.name}（front + rear，每侧 {per_lens_workers} 线程{core_hint}）',
            state='开始',
        )
        if parallel:
            ctx = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
                f_job = pool.submit(_run_lens_worker, front_req, True)
                r_job = pool.submit(_run_lens_worker, rear_req, True)
                f_code = f_job.result()
                r_code = r_job.result()
        else:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix='calib-pair') as pool:
                f_job = pool.submit(workflow.run, front_req, defer_install=True)
                r_job = pool.submit(workflow.run, rear_req, defer_install=True)
                f_code = f_job.result()
                r_code = r_job.result()
        outcomes.extend(((str(front_target), f_code), (str(rear_target), r_code)))
        if f_code != 0 or r_code != 0:
            failed_sessions.add(session)


def _refine_and_evaluate_paired_sessions(
    args: argparse.Namespace,
    front_targets: list[Path],
    paired_sessions: set[Path],
    front_requests: dict[Path, object],
    rear_requests: dict[Path, object],
    outcomes: list[tuple[str, int]],
    failed_sessions: set[Path],
) -> tuple[list[Path], dict[Path, tuple[Path, Path]]]:
    passed_paired_sessions: list[Path] = []
    effective_outputs: dict[Path, tuple[Path, Path]] = {}
    if args.dry_run:
        return passed_paired_sessions, effective_outputs
    from umi.calibration import joint

    refined_sessions: set[Path] = set()
    for target in front_targets:
        session = target.expanduser().resolve().parent
        if session not in paired_sessions or session in failed_sessions:
            continue
        effective_outputs[session] = (
            front_requests[session].output_directory,
            rear_requests[session].output_directory,
        )
        try:
            dual_video = inputs.discover_dual_recording(session)
        except ValueError as error:
            runtime.console.write(f'{session.parent.name}/{session.name} · 双板输入无效：{error}', state='失败')
            outcomes.append((f'{session.parent.name}/{session.name} · 双板联合精修', 2))
            failed_sessions.add(session)
            continue
        if dual_video is None:
            continue
        if args.intrinsics_source == 'factory':
            runtime.console.write(
                f'检测到 {dual_video.parent}，但当前为 --intrinsics factory 模式（双板联合精修仅支持实测 measured KB4），本次跳过 dual/',
                state='提醒',
            )
            continue
        runtime.console.write(f'双板联合精修：{dual_video}', state='开始')
        try:
            res = joint.refine_session(
                session, dual_video,
                rear_tag_size_mm=args.rear_tag_size_mm, config_path=args.config, force=args.force,
            )
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            runtime.console.write(
                f'双板联合精修失败：{error}（单目结果未受污染；请重录或移走 {dual_video.parent} 后重试）',
                state='失败',
            )
            outcomes.append((f'{session.parent.name}/{session.name} · 双板联合精修', 1))
            failed_sessions.add(session)
            continue
        if res['status'] != 'passed':
            reasons = joint.format_failure_summary(res.get('report'))
            runtime.console.write(
                f'双板联合精修未通过：{reasons}（已阻断安装，单目结果未受污染；'
                f'重录 dual/ 后可直接执行 ./umi-calib.sh joint {session} --install，或移走 {dual_video.parent} 安装单目）',
                state='失败',
            )
            outcomes.append((f'{session.parent.name}/{session.name} · 双板联合精修', 1))
            failed_sessions.add(session)
            continue
        effective_outputs[session] = (res['front_output'], res['rear_output'])
        refined_sessions.add(session)
        outcomes.append((f'{session.parent.name}/{session.name} · 双板联合精修', 0))

    for target in front_targets:
        session = target.expanduser().resolve().parent
        if session not in paired_sessions or session in failed_sessions:
            continue
        front_out, rear_out = effective_outputs[session]
        if session in refined_sessions:
            workflow.show_paired_summary(front_out, rear_out)
            pair_code = 0
        else:
            pair_code = workflow.evaluate_pair(front_out, rear_out, config_path=args.config)
        outcomes.append((f'{session.parent.name}/{session.name} · 双镜头成对验收', pair_code))
        if pair_code != 0:
            failed_sessions.add(session)
        else:
            passed_paired_sessions.append(session)
    return passed_paired_sessions, effective_outputs


def _install_paired_and_deferred_sessions(
    args: argparse.Namespace,
    front_targets: list[Path],
    passed_paired_sessions: list[Path],
    effective_outputs: dict[Path, tuple[Path, Path]],
    front_requests: dict[Path, object],
    deferred_e: list[Path],
    outcomes: list[tuple[str, int]],
    failed_sessions: set[Path],
) -> None:
    if not args.install or args.dry_run:
        return
    for session in passed_paired_sessions:
        front_out, _ = effective_outputs[session]
        install_code = devices.install(front_out)
        if install_code != 0:
            failed_sessions.add(session)
            outcomes.append((f"{session / 'front'} (install)", install_code))
            continue
        e_dir = _needs_deferred_base_tag(session / 'front', front_requests[session])
        if e_dir is not None:
            deferred_e.append(e_dir)

    if len(front_targets) >= 2 and deferred_e:
        import shutil

        for e_dir in deferred_e:
            runtime.console.write(f'自动补跑 E 段 base_tag：{e_dir}', state='开始')
            bt_args = argparse.Namespace(
                inputs=[e_dir], tag_id=None, base_tag_size_mm=None,
                tag_size_mm=getattr(args, 'tag_size_mm', None),
                workers=getattr(args, 'workers', None), out=None, install=True,
            )
            code = _run_base_tag_calibration(bt_args)
            if code == 0:
                dest_front = effective_outputs.get(e_dir.parent.parent, (None, None))[0]
                if dest_front is not None and dest_front.is_dir():
                    for extra_name in ('base_tag_extrinsic.json', 'base_tag_report.json'):
                        src_extra = e_dir / extra_name
                        if src_extra.is_file():
                            shutil.copyfile(src_extra, dest_front / extra_name)
            outcomes.append((f'{e_dir} (base-tag)', code))

    for session in passed_paired_sessions:
        if session in failed_sessions:
            continue
        _, rear_out = effective_outputs[session]
        install_code = devices.install(rear_out)
        if install_code != 0:
            failed_sessions.add(session)
            outcomes.append((f"{session / 'rear'} (install)", install_code))


def _run_batch_calibration(args: argparse.Namespace, targets: list[Path], *, parallel: bool = True) -> int:
    """Orchestrate multi-lens / multi-camera calibration with paired joint cross-lens acceptance."""
    front_targets = [target for target in targets if target.name == 'front']
    rear_targets = [target for target in targets if target.name == 'rear']
    rear_by_session = {target.expanduser().resolve().parent: target for target in rear_targets}
    paired_sessions = {target.expanduser().resolve().parent for target in front_targets} & set(rear_by_session)
    outcomes: list[tuple[str, int]] = []
    failed_sessions: set[Path] = set()
    front_requests: dict[Path, object] = {}
    rear_requests: dict[Path, object] = {}
    deferred_e: list[Path] = []

    _run_paired_lens_sessions(
        args, front_targets, rear_by_session, paired_sessions, parallel=parallel,
        front_requests=front_requests, rear_requests=rear_requests, outcomes=outcomes, failed_sessions=failed_sessions,
    )
    for target in front_targets:
        session = target.expanduser().resolve().parent
        is_paired = session in paired_sessions
        if is_paired and not args.dry_run:
            continue
        request = inputs.parse_run_args(args, folder=target)
        front_requests[session] = request
        runtime.console.write(f'批跑前镜头：{target}', state='开始')
        code = workflow.run(request, defer_install=is_paired) if is_paired else workflow.run(request)
        outcomes.append((str(target), code))
        if code != 0:
            failed_sessions.add(session)
        elif not is_paired and args.install and not args.dry_run:
            e_dir = _needs_deferred_base_tag(target, request)
            if e_dir is not None:
                deferred_e.append(e_dir)

    for target in rear_targets:
        session = target.expanduser().resolve().parent
        is_paired = session in paired_sessions
        if is_paired and not args.dry_run:
            continue
        if session in failed_sessions:
            runtime.console.write(f'跳过后镜头 {target}：同目录 front 标定未通过', state='失败')
            outcomes.append((str(target), 1))
            continue
        request = inputs.parse_run_args(args, folder=target)
        rear_requests[session] = request
        runtime.console.write(f'批跑后镜头：{target}', state='开始')
        code = workflow.run(request, defer_install=True) if is_paired else workflow.run(request)
        outcomes.append((str(target), code))
        if code != 0:
            failed_sessions.add(session)

    passed_paired_sessions, effective_outputs = _refine_and_evaluate_paired_sessions(
        args, front_targets, paired_sessions, front_requests, rear_requests, outcomes, failed_sessions,
    )
    _install_paired_and_deferred_sessions(
        args, front_targets, passed_paired_sessions, effective_outputs,
        front_requests, deferred_e, outcomes, failed_sessions,
    )

    from umi.infra.terminal import badge as terminal_badge, display_path

    ok_count = sum(1 for _, code in outcomes if code == 0)
    runtime.console.section(f'批跑标定汇总 · {ok_count}/{len(outcomes)} 通过')
    runtime.console.block([
        f"  {terminal_badge('PASS' if code == 0 else 'FAIL')} {display_path(label)}"
        for label, code in outcomes
    ])
    return 0 if all(code == 0 for _, code in outcomes) else 1


def _run_precheck(args: argparse.Namespace) -> int:
    from av.error import FFmpegError
    from cv2 import error as OpenCVError

    from umi.calibration import precheck

    try:
        return precheck.run_precheck(
            args.folders,
            json_output=args.json_output,
            rear_tag_size_mm=getattr(args, 'rear_tag_size_mm', None),
            plot_dir=getattr(args, 'plot_dir', None),
        )
    except (OSError, ValueError, RuntimeError, KeyError, FFmpegError, OpenCVError, YAMLError) as error:
        runtime.console.write(str(error), state='失败')
        return 2
    except KeyboardInterrupt:
        runtime.console.write('现场快检已中断', state='中断')
        return 130


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog='umi-calib.sh', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='重复执行 run 或 verify 会自动续跑或复用相同输入的结果。\n'
               '安装前先检查报告。参数帮助：./umi-calib.sh <子命令> --help。')
    commands = parser.add_subparsers(dest='cmd', metavar='子命令')
    joint = commands.add_parser(
        'joint',
        description='双 AprilGrid（或兼容旧海报模式）联合精修前后镜头空间外参，生成可安装标准结果',
    )
    joint.add_argument('session', type=Path, help='同时包含 front/ 和 rear/ 实测标定结果的设备日期目录')
    joint.add_argument('dual_board', nargs='?', type=Path, help='双板 X3 原片路径；省略时自动从 <session>/dual/ 发现')
    joint.add_argument('--out', type=Path, help='精修输出目录；省略时默认输出到 <session>/dual/calibration_result/')
    joint.add_argument('--cache', type=Path, help='可跨运行复用的板观测缓存目录；默认在输出目录 observations/ 下')
    joint.add_argument('--rear-tag-size-mm', type=float, help='后板 AprilGrid 黑框实测边长（mm）；省略时与前板相同')
    joint.add_argument('--poster-layout', type=Path, help='兼容旧海报模式：指定后镜头观看的海报布局文件（默认使用双 AprilGrid 模式）')
    joint.add_argument('--recompute', dest='force', action='store_true', help='忽略已有精修报告，强制重算（保留 observations/ 缓存）')
    joint.add_argument('--expert-config', dest='config', type=Path, help='显式专家 YAML 覆盖配置')
    joint.add_argument('--workers', type=int, help='每个板检测任务的工作线程数')
    joint.add_argument('--install', action='store_true', help='精修验收通过后自动安装 front 与 rear 精修结果')
    base_tag_parser = commands.add_parser(
        'base-tag',
        description='双机对拍 AprilGrid 闭环求解夹爪基座标签相对工作镜头（front）的刚性外参',
    )
    base_tag_parser.add_argument(
        'inputs',
        nargs='+',
        type=Path,
        help='包含 2 个 .insv 的 E/ 目录，或 2 个双机对拍 .insv 文件（静止模式下按 IMU 自动识别目标机与观测机）',
    )
    base_tag_parser.add_argument('--tag-id', type=int, help='目标夹爪 base_tag 的 DICT_4X4_100 标签 ID（0–99）；省略时按 hardware/grippers/gripper.yaml 候选 ID 从观测视频自动识别')
    base_tag_parser.add_argument('--base-tag-size-mm', type=float, help='目标 base_tag 黑色外框实测边长（mm）；省略时从 hardware/grippers/gripper.yaml 自动读取')
    base_tag_parser.add_argument('--tag-size-mm', type=float, help='单次覆盖 AprilGrid 标签黑框实测边长（mm，不含白边）；默认读取 config/algorithms/calibration.yaml')
    base_tag_parser.add_argument('--workers', type=int, help='板检测与标签检测的工作线程数')
    base_tag_parser.add_argument('--out', type=Path, help='输出 base_tag 外参 JSON 文件路径；省略时写到目标录像旁的 base_tag_extrinsic.json')
    base_tag_parser.add_argument('--install', action='store_true', help='标定通过后自动登记到设备档案')
    run_parser = commands.add_parser('run', description=(
        '从 A/B/C/D（及 front 可选 E、日期目录可选 dual）录像求解、验收并自动对照工厂参数\n'
        '支持传单个 front / rear 目录，或直接传包含 front/ 与 rear/ 的日期/多相机目录（自动分别求解 front 与 rear；'
        '存在 dual/ 且为 measured 模式时自动执行双 AprilGrid 联合精修，完成同批成对联合验收后再统一安装并补跑 E 段 base-tag）。\n'
        '默认用 A 求内参，工厂内参模式用 A 验证；B/C/D 仍须实测验收；front 与 rear 均可完全独立求解与安装。'))
    run_parser.add_argument('folders', nargs='+', type=Path, help='一个或多个 front / rear 目录，或包含 front/、rear/（及可选 dual/）子目录的日期目录')
    run_parser.add_argument('--intrinsics', dest='intrinsics_source', choices=('measured', 'factory'), default='measured',
                            help='内参来源：measured 用 A 段实测 KB4，factory 用工厂 MEI 拟合 KB4 并以 A 段独立验证；默认 %(default)s')
    run_parser.add_argument('--out', type=Path, help='结果目录基名，默认 calibration_result；factory 加 _factory 后缀')
    run_parser.add_argument("--install", action="store_true", help='检查通过后登记相机参数（含 E 段 base_tag 外参）')
    run_parser.add_argument("--tag-size-mm", type=float, help="单次覆盖 AprilGrid 标签黑框实测边长（mm，不含白边）；默认读取 config/algorithms/calibration.yaml")
    run_parser.add_argument("--rear-tag-size-mm", type=float, help="双板联合精修时后板 AprilGrid 黑框实测边长（mm）；省略时与前板相同")
    run_parser.add_argument('--recompute', dest='force', action='store_true', help='忽略已有结果，强制在 calibration_result/ 原地重算')
    run_parser.add_argument("--expert-config", dest='config', type=Path, help='显式专家 YAML 覆盖配置')
    run_parser.add_argument("--dry-run", action="store_true", help="只检查输入与生效参数，不创建输出或运行算法")
    verify_parser = commands.add_parser("verify", description="用 C 段录像复查已有工作镜头标定，不生成或启用新参数")
    verify_parser.add_argument("video", help="C 段录像（录制要点见 docs/02-相机标定.md）")
    verify_parser.add_argument("--tag-size-mm", type=float, help="单次覆盖 AprilGrid 标签黑框实测边长（mm，不含白边）；默认读取 config/algorithms/calibration.yaml")
    verify_parser.add_argument("--expert-config", dest='config', type=Path, help='显式专家 YAML 覆盖配置')
    verify_parser.add_argument('--use-gripper-mask', action='store_true', help='使用工作镜头夹爪遮罩验证装配后的 C 段录像')
    recheck_parser = commands.add_parser('recheck', description='仅按新验收规则重新评估已有完整报告')
    recheck_parser.add_argument("out", type=Path, help="已有完整标定结果目录")
    recheck_parser.add_argument("--expert-config", dest='config', type=Path, help="用于重新评估的标定专家 YAML 覆盖配置")
    install_parser = commands.add_parser("install", description="安装已通过验收的标定结果（日期目录存在有效双板精修时自动优先安装；也支持单镜头目录、具体结果目录/JSON 或历史版本 ID 回滚）")
    install_parser.add_argument("asset", help="日期目录、front/rear 目录、calibration_result 目录、rear/base_tag/flange_camera JSON，或 devices --all 中的历史版本 ID")
    install_parser.add_argument("--serial", help="可选：当安装 JSON 中未内置 camera_serial 时显式指定目标相机序列号")
    inventory = commands.add_parser('devices', description='只读检查各镜头的当前参数与套件来源选择')
    inventory.add_argument('--kit', help='检查指定套件的前后镜头来源与当前参数，例如 kit_002')
    inventory.add_argument('--all', dest='show_all', action='store_true', help='展开显示全部历史归档版本（含版本号、日期与关键指标）')
    inventory.add_argument('--json', dest='json_output', action='store_true', help='输出机器可读的检查报告')
    uninstall_parser = commands.add_parser(
        'uninstall',
        description='下线一台或多台相机的已安装标定档案（清空设备档案记录与历史版本，不影响原片与结果目录）',
    )
    uninstall_parser.add_argument('serials', nargs='+', metavar='serial', help='待下线相机的完整序列号（支持一次传多个）')
    precheck_parser = commands.add_parser(
        'precheck',
        description='10 秒级现场录片快检（只读内存稀疏抽帧与 IMU 检查，覆盖 front/rear/dual 及放串/重复原片防呆，不写结果目录）',
    )
    precheck_parser.add_argument('folders', nargs='+', type=Path, help='一个或多个 front / rear 目录，或包含 front/、rear/（及可选 dual/）子目录的日期目录')
    precheck_parser.add_argument('--rear-tag-size-mm', type=float, help='双板快检时后板 AprilGrid 黑框边长（mm，可选）')
    precheck_parser.add_argument('--plot-dir', type=Path, help='可选导出 A 段鱼眼外圈覆盖分布图与四向极值抽帧图的目录')
    precheck_parser.add_argument('--json', dest='json_output', action='store_true', help='以 JSON 格式输出体检结果')
    commands.add_parser('check', description='检查标定组件是否装好')
    parser.epilog = grouped_help(commands.choices, ('precheck', 'run', 'verify', 'install', 'devices')) + "\n\n" + parser.epilog
    return parser


if __name__ == '__main__':
    raise SystemExit(main(prepare_environment=True))
