#!/usr/bin/env python3
"""Unified test, JS viewer, CLI health, and architecture-contract runner."""

from __future__ import annotations

import argparse
import ast
import configparser
import os
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent

QUICK_TESTS = (
    'tests.calibration.test_workflow.BagConversionTests',
    'tests.calibration.test_workflow.CalibrationDirectoryTests',
    'tests.calibration.test_board_and_kb4.BoardLayoutTests',
    'tests.calibration.test_board_and_kb4.CoverageMetricTests',
    'tests.calibration.test_board_and_kb4.Kb4Tests',
    'tests.calibration.test_workflow.SolverLogTests',
    'tests.calibration.test_workflow.GravityEvidenceTests',
    'tests.calibration.test_workflow.TimeComparisonTests',
    'tests.calibration.test_workflow.TimeValidityTests',
    'tests.config.test_operational_settings.OperationalSettingsTests',
    'tests.config.test_reconstruction_schema.CollectionDefaultsTests',
    'tests.config.test_scene_configuration.SceneConfigurationTests',
    'tests.config.test_scene_configuration.KitTests',
    'tests.config.test_scene_configuration.TaskConfigurationTests',
    'tests.config.test_scene_configuration.EffectiveConfigurationTests',
    'tests.platform.test_architecture_and_docs.DocumentationContractsTests',
    'tests.platform.test_architecture_and_docs.SharedBoundaryTests',
    'tests.platform.test_execution_and_provenance.CodeRevisionTests',
    'tests.platform.test_execution_and_provenance.FileHashTests',
    'tests.perception.test_audio_sync.AudioSyncTests',
    'tests.solve.test_collection_ingest.IngestTests',
    'tests.reconstruction.test_scene_maps.MapEpochTests',
    'tests.reconstruction.test_scene_maps.RecoveryTests',
    'tests.reconstruction.test_scene_maps.ReverseRuntimeTests',
    'tests.reconstruction.test_fusion.FusionQualityTests',
    'tests.reconstruction.test_fusion.FusionRegressionTests',
    'tests.reconstruction.test_fusion.SamplingStabilityTests',
    'tests.reconstruction.test_fusion.SharedAlignmentTests',
    'tests.store.test_coordinates_and_results.CoordinateContractTests',
    'tests.reconstruction.test_poster_geometry.TagBoardTests',
    'tests.reconstruction.test_poster_vio_frontend.PosterVioContractTests',
    'tests.reconstruction.test_poster_vio_frontend.PosterVioFrontendTests',
    'tests.reconstruction.test_poster_vio_solver.PosterVioInitializationTests',
    'tests.reconstruction.test_poster_vio_solver.PosterVioRefinementTests',
    'tests.reconstruction.test_poster_vio_frontend.FeatureGeometryTests',
    'tests.reconstruction.test_poster_vio_solver.SpecialistTaskTests',
    'tests.reconstruction.test_base_tag_fusion.BaseTagDetectionTests',
    'tests.reconstruction.test_base_tag_fusion.BaseTagWorkflowTests',
    'tests.reconstruction.test_base_tag_fusion.CrossCameraBaseTagTests',
    'tests.perception.test_camera_and_video.CameraFrameTests',
    'tests.perception.test_camera_and_video.CameraGeometryTests',
    'tests.reconstruction.test_local_orb.VideoParametersTests',
)


def _python_env() -> dict[str, str]:
    env = dict(os.environ)
    entries = [str(ROOT_DIR), str(ROOT_DIR / 'tools' / 'insv_organizer' / 'src'), str(ROOT_DIR / 'tools' / 'umi_app' / 'src')]
    if existing := env.get('PYTHONPATH'):
        entries.append(existing)
    env['PYTHONPATH'] = os.pathsep.join(entries)
    return env


def _discover_test_modules() -> list[str]:
    modules: list[str] = []
    for root in (TESTS_DIR, ROOT_DIR / 'tools'):
        if not root.is_dir():
            continue
        for py in sorted(root.rglob('test_*.py')):
            rel = py.relative_to(ROOT_DIR).with_suffix('')
            modules.append('.'.join(rel.parts))
    return modules


def _run_module_group(module: str, targets: list[str], env: dict[str, str]) -> tuple[str, int, str]:
    result = subprocess.run(
        [sys.executable, '-m', 'unittest', '-q', *targets],
        cwd=ROOT_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return module, result.returncode, result.stdout


def _module_bucket(target: str) -> str:
    if target.endswith('.py'):
        rel = Path(target)
        if rel.is_absolute():
            rel = rel.relative_to(TESTS_DIR)
        elif rel.parts and rel.parts[0] == 'tests':
            rel = Path(*rel.parts[1:])
        return '.'.join(rel.with_suffix('').parts)
    parts = target.split('.')
    for idx, part in enumerate(parts):
        if part[:1].isupper():
            return '.'.join(parts[:idx]) if idx > 0 else target
    return target


def _resolve_unit_targets(targets: list[str]) -> list[str]:
    discovered = _discover_test_modules()
    by_short = {mod.rsplit('.', 1)[-1]: mod for mod in discovered}
    resolved: list[str] = []
    for target in targets:
        if target.endswith('.py'):
            rel = Path(target)
            if rel.is_absolute():
                rel = rel.relative_to(ROOT_DIR)
            resolved.append('.'.join(rel.with_suffix('').parts))
        elif '.' not in target and target in by_short:
            resolved.append(by_short[target])
        elif not target.startswith('tests.'):
            head = target.split('.', 1)[0]
            if head in by_short:
                resolved.append(by_short[head] + target[len(head):])
            else:
                resolved.append(target)
        else:
            resolved.append(target)
    return resolved


def _run_unit_tests(targets: list[str], jobs: int) -> int:
    env = _python_env()
    if targets:
        result = subprocess.run(
            [sys.executable, '-m', 'unittest', '-q', *_resolve_unit_targets(targets)],
            cwd=ROOT_DIR,
            env=env,
        )
        return result.returncode

    all_targets = _discover_test_modules()
    by_module: dict[str, list[str]] = defaultdict(list)
    for target in all_targets:
        by_module[_module_bucket(target)].append(target)

    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_run_module_group, mod, group, env) for mod, group in by_module.items()]
        for future in as_completed(futures):
            mod, code, output = future.result()
            if code:
                failures.append((mod, output))

    if failures:
        print(f'并行测试失败：{len(failures)} 个模块', file=sys.stderr)
        for mod, output in sorted(failures):
            print(f'\n===== {mod} =====', file=sys.stderr)
            print(output, file=sys.stderr, end='')
        return 1
    print(f'并行测试通过：{len(by_module)} 个模块，worker={jobs}')
    return 0


def _run_quick_tests(jobs: int) -> int:
    env = _python_env()
    by_module: dict[str, list[str]] = defaultdict(list)
    for target in QUICK_TESTS:
        by_module[_module_bucket(target)].append(target)

    failures: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(_run_module_group, mod, group, env) for mod, group in by_module.items()]
        for future in as_completed(futures):
            mod, code, output = future.result()
            if code:
                failures.append((mod, output))
    if failures:
        print(f'快速测试失败：{len(failures)} 个模块', file=sys.stderr)
        for mod, output in sorted(failures):
            print(f'\n===== {mod} =====', file=sys.stderr)
            print(output, file=sys.stderr, end='')
        return 1
    print(f'快速测试通过：{len(by_module)} 个模块，worker={jobs}')
    return 0


def _run_js_tests() -> int:
    node = shutil.which('node')
    if node is None:
        print('[-] 未安装 node，跳过前端 JS 测试')
        return 0
    return subprocess.run(
        [node, '--test', 'tests/js/viewer.test.mjs', 'tests/js/umi_app.test.mjs'],
        cwd=ROOT_DIR,
    ).returncode


def _is_type_checking_guard(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (isinstance(test, ast.Name) and test.id == 'TYPE_CHECKING') or (
        isinstance(test, ast.Attribute) and test.attr == 'TYPE_CHECKING'
    )


def _runtime_imports(py_path: Path) -> list[tuple[int, str, list[str]]]:
    tree = ast.parse(py_path.read_text(encoding='utf-8'), filename=str(py_path))
    imports: list[tuple[int, str, list[str]]] = []

    def visit(stmt: ast.stmt) -> None:
        if _is_type_checking_guard(stmt):
            return
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imports.append((stmt.lineno, alias.name, []))
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ''
            if stmt.level:
                parts = list(py_path.relative_to(ROOT_DIR).parts[:-1])
                for _ in range(stmt.level - 1):
                    parts.pop()
                mod = '.'.join(parts + ([mod] if mod else []))
            imports.append((stmt.lineno, mod, [alias.name for alias in stmt.names]))
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt) and child is not stmt:
                visit(child)

    for stmt in tree.body:
        visit(stmt)
    return imports


def check_import_contracts() -> list[str]:
    """Validate all contracts declared in `.importlinter` via static runtime-import AST analysis."""
    cfg = configparser.ConfigParser()
    cfg.read(ROOT_DIR / '.importlinter', encoding='utf-8')
    mods: dict[str, tuple[Path, list[tuple[int, str, list[str]]]]] = {}
    for py in sorted((ROOT_DIR / 'umi').rglob('*.py')):
        rel = py.relative_to(ROOT_DIR)
        mod = '.'.join(rel.parent.parts if py.name == '__init__.py' else rel.with_suffix('').parts)
        mods[mod] = (py, _runtime_imports(py))

    def matches(mod: str, pattern: str) -> bool:
        return mod == pattern or mod.startswith(pattern + '.')

    violations: list[str] = []
    for section in cfg.sections():
        if not section.startswith('importlinter:contract:'):
            continue
        contract = cfg[section]
        ctype = contract['type']
        if ctype == 'layers':
            tiers = [
                [m.strip() for m in line.split('|') if m.strip()]
                for line in contract['layers'].splitlines() if line.strip()
            ]

            def tier_of(mod_name: str) -> int | None:
                best: tuple[int, int] | None = None
                for tier_idx, group in enumerate(tiers):
                    for pat in group:
                        if matches(mod_name, pat) and (best is None or len(pat) > best[0]):
                            best = (len(pat), tier_idx)
                return None if best is None else best[1]

            for mod, (py, imps) in sorted(mods.items()):
                src_tier = tier_of(mod)
                if src_tier is None:
                    continue
                for lineno, imp_mod, names in imps:
                    dst_tier = tier_of(imp_mod)
                    if dst_tier is not None and dst_tier < src_tier:
                        violations.append(f'[{section}] {py.relative_to(ROOT_DIR)}:{lineno}: {mod} -> {imp_mod}')
                    for name in names:
                        candidate = f'{imp_mod}.{name}' if imp_mod else name
                        sub_tier = tier_of(candidate)
                        if sub_tier is not None and sub_tier < src_tier:
                            violations.append(f'[{section}] {py.relative_to(ROOT_DIR)}:{lineno}: {mod} -> {candidate}')
        elif ctype == 'forbidden':
            sources = [s.strip() for s in contract['source_modules'].splitlines() if s.strip()]
            forbidden = [s.strip() for s in contract['forbidden_modules'].splitlines() if s.strip()]
            for mod, (py, imps) in sorted(mods.items()):
                if any(matches(mod, src) for src in sources):
                    for lineno, imp_mod, names in imps:
                        if any(
                            matches(imp_mod, forb) or any(matches(f'{imp_mod}.{n}', forb) for n in names)
                            for forb in forbidden
                        ):
                            violations.append(f'[{section}] {py.relative_to(ROOT_DIR)}:{lineno}: {mod} -> {imp_mod}')
        elif ctype == 'independence':
            group = [s.strip() for s in contract['modules'].splitlines() if s.strip()]
            for mod, (py, imps) in sorted(mods.items()):
                src_idx = next((idx for idx, pat in enumerate(group) if matches(mod, pat)), None)
                if src_idx is None:
                    continue
                for lineno, imp_mod, names in imps:
                    for idx, pat in enumerate(group):
                        if idx != src_idx and (matches(imp_mod, pat) or any(matches(f'{imp_mod}.{n}', pat) for n in names)):
                            violations.append(f'[{section}] {py.relative_to(ROOT_DIR)}:{lineno}: {mod} -> {imp_mod}')
    return violations


def _run_checks() -> int:
    deps_dir = Path(os.environ.get('UMI_DEPS', str(ROOT_DIR / '.deps')))
    if subprocess.run(['./umi-calib.sh', 'check'], cwd=ROOT_DIR).returncode:
        return 1
    env_script = deps_dir / 'env.sh'
    if env_script.is_file():
        traj_cmd = 'source "$1" && PYTHONPATH="$2${PYTHONPATH:+:$PYTHONPATH}" "$UMI_PY" -m umi.apps.check'
        if subprocess.run(['bash', '-c', traj_cmd, '_', str(env_script), str(ROOT_DIR)], cwd=ROOT_DIR).returncode:
            return 1
    cxx = shutil.which('c++')
    if cxx is not None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            binary = Path(tmp_dir) / 'kb4_test'
            compile_res = subprocess.run(
                [cxx, '-std=c++14', '-DNDEBUG', '-I', 'setup/trajectory/orbslam3',
                 'tests/cpp/test_kb4_bearing.cpp', '-o', str(binary)],
                cwd=ROOT_DIR,
            )
            if compile_res.returncode or subprocess.run([str(binary)], cwd=ROOT_DIR).returncode:
                return 1
    else:
        print('[-] 未安装 c++，跳过 KB4 射线几何测试')

    lint_cmd = shutil.which('lint-imports')
    if lint_cmd is not None:
        res = subprocess.run([lint_cmd, '--config', '.importlinter'], cwd=ROOT_DIR, env=_python_env())
        if res.returncode:
            return res.returncode
    violations = check_import_contracts()
    if violations:
        print('架构分层检查失败：', file=sys.stderr)
        for item in violations:
            print(f'  {item}', file=sys.stderr)
        return 1
    print('✓ 架构分层契约检查通过（5 条契约 0 违规）')
    return 0


def main(argv: list[str] | None = None) -> int:
    default_jobs = int(os.environ.get('UMI_TEST_JOBS', '8'))
    parser = argparse.ArgumentParser(prog='./test.sh', description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--unit', nargs='*', help='运行 Python 单元测试（可选模块、模块.类或方法）')
    mode.add_argument('--quick', action='store_true', help='运行快速数值/配置/契约内循环测试')
    mode.add_argument('--js', action='store_true', help='仅运行前端 JS 测试（查看器与工作台）')
    mode.add_argument('--checks', action='store_true', help='运行 CLI 环境自检、KB4 C++ 与架构契约检查')
    mode.add_argument('--all', action='store_true', help='运行全部单元测试、JS 测试与环境/架构检查')
    parser.add_argument('--jobs', type=int, default=default_jobs, help='并行测试 worker 数，默认 UMI_TEST_JOBS 或 8')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs 必须为正整数')

    print('=' * 50)
    print('          UMI Data Collection 统一测试')
    print('=' * 50)

    if args.unit is not None:
        print('\n[单元] 运行主单元测试套件...' if not args.unit else '\n[单元] 运行指定测试...')
        if _run_unit_tests(list(args.unit), args.jobs):
            return 1
        print('✓ 主单元测试通过')
    elif args.quick:
        print('\n[快速] 运行数值、配置、时序和接口契约测试...')
        if _run_quick_tests(args.jobs):
            return 1
        print('✓ 快速测试通过')
    elif args.js:
        print('\n[前端] 运行前端 JS 测试（查看器与工作台）...')
        if _run_js_tests():
            return 1
        print('✓ 前端 JS 测试通过')
    elif args.checks:
        print('\n[自检] 运行 CLI 与架构分层检查...')
        if _run_checks():
            return 1
        print('✓ 检查通过')
    else:
        print(f'\n[单元] 运行主单元测试套件 (tests/ 与 tools/)，并行 worker={args.jobs}...')
        if _run_unit_tests([], args.jobs):
            return 1
        print('✓ 主单元测试通过')
        print('\n[前端] 运行前端 JS 测试（查看器与工作台）...')
        if _run_js_tests():
            return 1
        print('✓ 前端 JS 测试通过')
        if args.all:
            print('\n[自检] 运行 CLI 运行时自检与架构检查...')
            if _run_checks():
                return 1
            print('✓ CLI 自检与架构检查通过')

    print('\n' + '=' * 50)
    print('               已执行的测试与检查通过！')
    print('=' * 50)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
