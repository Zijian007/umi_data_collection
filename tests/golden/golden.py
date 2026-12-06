"""Golden regression harness for the umi/ refactor.

Runs the retained batch ``scenes/test_shelf/20261120_002`` through every
trajectory backend and compares published trajectories between two code
versions.  Raw recordings are hard-linked (not symlinked) so ingest path
checks see each variant as an independent batch.

    python tests/golden/golden.py prepare
    python tests/golden/golden.py run      [--backend B ...]   # uses ./umi-scene.sh
    python tests/golden/golden.py snapshot OUT [--backend B ...]
    python tests/golden/golden.py compare  BASE NEW [--position-tol M] [--rotation-tol DEG] [--exact]

Snapshots are written outside the repository (default ``~/umi_golden``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = PROJECT / 'scenes/test_shelf/20261120_002'
BACKENDS = ('poster_vio', 'poster_independent', 'scene_map')
SNAPSHOT_FILES = ('episode.json', 'bimanual.csv', 'poster_vio/quality.json', 'reconstruction.json')
ARMS = ('left', 'right')


def variant(backend: str) -> Path:
    return PROJECT / f'scenes/golden_{backend}/{SOURCE.name}'


def _collection_for(backend: str) -> str:
    text = (SOURCE / 'collection.yaml').read_text(encoding='utf-8')
    marker = '    mode: poster_vio'
    if marker not in text:
        raise SystemExit(f'{SOURCE}/collection.yaml 中找不到 "{marker}"，无法生成后端变体')
    return text.replace(marker, f'    mode: {backend}', 1)


def prepare(backends: list[str]) -> None:
    for backend in backends:
        target = variant(backend)
        if target.exists():
            shutil.rmtree(target.parent)
        for raw in sorted(SOURCE.rglob('*.insv')):
            relative = raw.relative_to(SOURCE)
            if relative.parts[0].startswith('.'):
                continue
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(raw, destination)
        (target / 'collection.yaml').write_text(_collection_for(backend), encoding='utf-8')
        print(f'prepared {target.relative_to(PROJECT)}')


def run(backends: list[str], extra: list[str], *, cpu_only: bool = False) -> int:
    failures = 0
    env = dict(os.environ)
    temp_dir = None
    extra_args = list(extra)
    if extra_args and extra_args[0] == '--':
        extra_args = extra_args[1:]
    if cpu_only:
        env['UMI_VIDEO_HWACCEL'] = 'cpu'
        temp_dir = tempfile.TemporaryDirectory(prefix='umi-golden-cpu-')
        cfg_path = Path(temp_dir.name) / 'cpu_flow.yaml'
        cfg_path.write_text('poster_vio:\n  frontend:\n    flow_backend: lk_cpu\n', encoding='utf-8')
        extra_args = ['--expert-config', str(cfg_path), *extra_args]
    try:
        for backend in backends:
            command = [str(PROJECT / 'umi-scene.sh'), 'run', str(variant(backend)), '--force', *extra_args]
            print('$', ' '.join(command), flush=True)
            failures += subprocess.call(command, cwd=PROJECT, env=env) != 0
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
    return failures


def _published_paths(batch: Path):
    results = batch / 'take_001/results'
    if not results.exists():
        raise SystemExit(f'{results} 不存在；先运行 run')
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from umi.store.task_results import result_paths

    return result_paths(results)


def snapshot(out: Path, backends: list[str], source: Path | None) -> None:
    for backend in backends:
        batch = source if source is not None else variant(backend)
        paths = _published_paths(batch)
        target = out / backend
        if target.exists():
            shutil.rmtree(target)
        sources = {name: paths.evidence / name for name in SNAPSHOT_FILES}
        sources.update({'episode.json': paths.manifest, 'bimanual.csv': paths.published / 'bimanual.csv'})
        for arm in ARMS:
            sources[f'{arm}/trajectory.csv'] = paths.published / arm / 'trajectory.csv'
            sources[f'{arm}/details/frames.csv'] = paths.evidence / arm / 'details/frames.csv'
        for name, source_file in sources.items():
            if source_file.is_file():
                output_file = target / name
                output_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, output_file)
        (target / 'SOURCE').write_text(f'{paths.run}\n', encoding='utf-8')
        print(f'snapshot {backend} <- {paths.run}')


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def _angle_deg(a: list[float], b: list[float]) -> float:
    # Chord form stays accurate for nearly identical rotations, unlike acos(dot).
    if sum(x * y for x, y in zip(a, b)) < 0:
        b = [-y for y in b]
    chord = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return math.degrees(4 * math.asin(min(1.0, chord / 2)))


def _compare_trajectory(base: Path, new: Path) -> dict:
    a, b = _rows(base), _rows(new)
    report = dict(rows=(len(a), len(b)), csv_identical=base.read_bytes() == new.read_bytes())
    count = min(len(a), len(b))
    position, rotation = [], []
    time_columns = {'row', 't_video_s', 't_episode_s'}
    pose_columns = {'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw'}
    measurements = a[0].keys() | b[0].keys() if count else set()
    measurements -= time_columns | pose_columns
    for left, right in zip(a[:count], b[:count]):
        if any(left.get(key) != right.get(key) for key in time_columns):
            report['time_mismatch'] = True
            break
        position.append(math.dist([float(left[k]) for k in 'xyz'], [float(right[k]) for k in 'xyz']))
        if any(left.get(key) != right.get(key) for key in measurements):
            report['measurement_mismatch'] = True
        rotation.append(_angle_deg([float(left[k]) for k in ('qx', 'qy', 'qz', 'qw')],
                                   [float(right[k]) for k in ('qx', 'qy', 'qz', 'qw')]))
    if position:
        report.update(position_max_m=max(position),
                      position_rms_m=math.sqrt(sum(p * p for p in position) / len(position)),
                      rotation_max_deg=max(rotation))
    return report


def _summary(episode: dict) -> dict:
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from umi.store.task_results import result_routing, scene_reference

    scene = scene_reference(episode)
    quality = scene.get('quality') or {}
    return dict(status=episode.get('status'), backend=scene.get('reconstruction_backend', 'scene_map'),
                scope=scene.get('scope', 'shared_scene'), rows=episode.get('rows'),
                attempts=[(item['backend'], item['status'], item.get('category'))
                          for item in result_routing(episode)['attempts']],
                common_interval_s=episode.get('common_interval_s'),
                quality_status=quality.get('status'),
                reprojection_rms_px=quality.get('reprojection_rms_px'),
                arms={arm: {k: result.get(k) for k in ('rows', 'path_length_m', 'constraint_fraction')}
                      for arm, result in (episode.get('arm_results') or {}).items()})


def _same_frame_support(left: Path, right: Path) -> bool:
    if not (left.is_file() and right.is_file()):
        return left.is_file() == right.is_file()
    # Two independent cold builds assign different IDs to the same physical map.
    generated_fields = {'map_version', 'map_frame_id'}
    return ([{key: value for key, value in row.items() if key not in generated_fields} for row in _rows(left)]
            == [{key: value for key, value in row.items() if key not in generated_fields} for row in _rows(right)])


def compare(base: Path, new: Path, position_tol: float, rotation_tol: float, *, exact: bool = False) -> int:
    failures = 0
    for backend in sorted(p.name for p in base.iterdir() if p.is_dir()):
        print(f'== {backend}')
        if not (new / backend).is_dir():
            print('  MISSING in new snapshot'); failures += 1
            continue
        summary_a = _summary(json.loads((base / backend / 'episode.json').read_text()))
        summary_b = _summary(json.loads((new / backend / 'episode.json').read_text()))
        for key in summary_a:
            if summary_a[key] != summary_b[key]:
                print(f'  {key}: {summary_a[key]!r} -> {summary_b[key]!r}')
        matching = ('status', 'backend', 'rows', 'scope', 'attempts', 'common_interval_s')
        if any(summary_a[key] != summary_b[key] for key in matching):
            failures += 1
        if exact:
            a, b = base / backend / 'bimanual.csv', new / backend / 'bimanual.csv'
            if a.is_file() != b.is_file() or (a.is_file() and a.read_bytes() != b.read_bytes()):
                print('  双手轨迹 CSV 不一致')
                failures += 1
        for arm in ARMS:
            path_a, path_b = base / backend / arm / 'trajectory.csv', new / backend / arm / 'trajectory.csv'
            if not path_a.exists():
                if path_b.exists():
                    print(f'  {arm}: 基线缺少该手的轨迹')
                    failures += 1
                continue
            if not path_b.exists():
                print(f'  {arm}: trajectory missing'); failures += 1
                continue
            report = _compare_trajectory(path_a, path_b)
            bad = (report['rows'][0] != report['rows'][1] or report.get('time_mismatch') or report.get('measurement_mismatch')
                   or report.get('position_max_m', 0) > position_tol
                   or report.get('rotation_max_deg', 0) > rotation_tol)
            if exact:
                frame_file = Path(arm) / 'details/frames.csv'
                same_support = _same_frame_support(base / backend / frame_file, new / backend / frame_file)
                report['frame_support_identical'] = same_support
                bad = bad or not report['csv_identical'] or not same_support
            failures += bool(bad)
            print(f'  {arm}: {"FAIL" if bad else "ok"} ' + json.dumps(report))
    print('RESULT:', 'FAIL' if failures else 'PASS')
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'run', 'snapshot'):
        command = sub.add_parser(name)
        command.add_argument('--backend', action='append', choices=BACKENDS)
        if name == 'snapshot':
            command.add_argument('out', type=Path)
            command.add_argument('--source', type=Path, help='直接对某个批次目录做快照（单后端）')
        if name == 'run':
            command.add_argument('--cpu', action='store_true', help='强制使用纯 CPU 编解码与 lk_cpu 光流进行确定性回归')
            command.add_argument('extra', nargs=argparse.REMAINDER)
    command = sub.add_parser('compare')
    command.add_argument('base', type=Path)
    command.add_argument('new', type=Path)
    command.add_argument('--position-tol', type=float, default=1e-4, help='米；默认 0.1 mm')
    command.add_argument('--rotation-tol', type=float, default=0.01, help='度')
    command.add_argument('--exact', action='store_true', help='核对轨迹 CSV 字节与逐帧支持字段')
    args = parser.parse_args()
    backends = list(getattr(args, 'backend', None) or BACKENDS)
    if args.command == 'prepare':
        prepare(backends)
    elif args.command == 'run':
        return run(backends, args.extra, cpu_only=args.cpu)
    elif args.command == 'snapshot':
        snapshot(args.out.expanduser(), backends, args.source)
    else:
        return compare(args.base.expanduser(), args.new.expanduser(), args.position_tol, args.rotation_tol, exact=args.exact)
    return 0


if __name__ == '__main__':
    sys.exit(main())
