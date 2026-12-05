"""ORB 安装布局、地图导出工具与二进制能力检查。"""

import functools
import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path

from umi.infra.paths import deps_root


def orb_executable(orb: Path, name: str = 'x3_mono_slam') -> Path:
    return orb / 'Examples/Monocular-Inertial' / name


def orb_directory(environment: Mapping[str, str]) -> Path:
    deps = deps_root(environment)
    return Path(environment.get('ORB3_DIR') or deps / 'src/ORB_SLAM3')


def orb_vocabulary(orb: Path, environment: Mapping[str, str]) -> Path:
    return Path(environment.get('ORB3_VOCAB') or orb / 'Vocabulary/ORBvoc.txt')


def orb_child_environment(orb: Path, environment: Mapping[str, str]) -> dict[str, str]:
    libraries = [str(orb / name) for name in ('lib', 'Thirdparty/DBoW2/lib', 'Thirdparty/g2o/lib')]
    if extra := environment.get('ORB3_EXTRA_LD'):
        libraries.append(extra)
    return dict(environment, LD_LIBRARY_PATH=':'.join(libraries))


def exporter_paths(environment=None) -> tuple[Path, Path]:
    environment = os.environ if environment is None else environment
    orb = orb_directory(environment)
    return orb_executable(orb, 'umi_export_atlas'), orb_vocabulary(orb, environment)


@functools.lru_cache(maxsize=64)
def _cached_capabilities_pairs(exe_str: str, mtime_ns: int, size: int, env_items: tuple[tuple[str, str], ...]) -> tuple[tuple[str, object], ...]:
    value = _query_capabilities(Path(exe_str), dict(env_items))
    return tuple(value.items())


def clear_capabilities_cache() -> None:
    _cached_capabilities_pairs.cache_clear()


def _query_capabilities(executable: Path, environment: Mapping[str, str]) -> dict:
    result = subprocess.run(
        [str(executable), '--capabilities'],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    value = json.loads(result.stdout)
    if not isinstance(value, dict):
        raise ValueError('ORB 能力声明必须是 JSON 对象')
    return value


def orb_capabilities(orb: Path, environment: dict[str, str] | None = None) -> dict:
    """查询并缓存 x3_mono_slam --capabilities 输出；旧二进制或不可执行时返回空字典。"""
    exe = orb_executable(Path(orb))
    try:
        stat = exe.stat()
    except OSError:
        return {}
    env = dict(os.environ if environment is None else environment)
    try:
        pairs = _cached_capabilities_pairs(str(exe), stat.st_mtime_ns, stat.st_size, tuple(sorted(env.items())))
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    return dict(pairs)


def require_forward_kb4(environment: Mapping[str, str] | None = None) -> dict:
    """检查所选二进制的能力声明，供工厂内参入口校验。"""
    environment = dict(os.environ if environment is None else environment)
    directory = environment.get('ORB3_DIR')
    if not directory:
        raise ValueError('工厂内参需要 ORB3_DIR 指向具有前向 KB4 能力的引擎')
    try:
        value = _query_capabilities(orb_executable(Path(directory)), environment)
        if (
            value.get('schema_version') != 1
            or value.get('kb4_geometry') != 'forward_v1'
            or value.get('maximum_ray_angle_degrees') != 85
        ):
            raise ValueError('前向 KB4 能力不匹配')
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ValueError(
            '所选 ORB 引擎不支持已验证的 <=85° 前向 KB4；请用 UMI_ORB_KB4_FORWARD=1 重新构建项目引擎'
        ) from error
    return value
