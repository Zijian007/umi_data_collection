"""进程内冻结的操作配置；与轨迹/标定算法 --config 独立。"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

try:
    from ruamel.yaml.error import YAMLError
    from umi.infra.files import read_yaml as _read_yaml
except ModuleNotFoundError:
    # 导出专用环境（如外部 LeRobot venv）可能仅安装了 PyYAML，未装 ruamel.yaml；仍须严格拒绝重复键。
    import yaml

    YAMLError = yaml.YAMLError

    class _StrictSafeLoader(yaml.SafeLoader):
        pass

    def _construct_mapping_no_duplicates(loader, node, deep=False):
        mapping = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise ValueError(f'YAML 存在重复键：{key!r}')
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _StrictSafeLoader.add_constructor(
        yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping_no_duplicates
    )

    def _read_yaml(path: Path) -> dict:
        with path.open(encoding='utf-8') as stream:
            document = yaml.load(stream, Loader=_StrictSafeLoader)
        if not isinstance(document, dict):
            raise ValueError(f'{path} 需要 YAML 映射（键: 值）；空内容请写 {{}}')
        return document

from umi.infra.paths import CONFIG_ROOT, PROJECT_ROOT

DIRECTORY = CONFIG_ROOT / 'operations'
SNAPSHOT_ENV = 'UMI_SETTINGS_SNAPSHOT'
EXPORT_LEROBOT_VERSIONS = ('v2.1', 'v3.0')
RUNTIME_VIDEO_HWACCELS = ('auto', 'cuda', 'cpu')
# Schema only: defaults live exclusively in config/operations/*.yaml.
SCHEMA = {
    'storage': {
        'data_root': (str, None, None),
    },
    'runtime': {
        **{k: (int, 1, None) for k in ('decode_threads', 'opencv_threads', 'solve_jobs',
            'calibration_opencv_threads', 'calibration_max_workers',
            'calibration_bag_threads', 'arm_min_cpus', 'slam_timeout_base_s',
            'slam_timeout_per_30_frames_s', 'map_export_timeout_s')},
        'calibration_reserved_cpus': (int, 0, None),
        'video_hwaccel': (str, None, None),
    },
    'viewer': {
        **{k: (int, 1, None) for k in ('decode_concurrency', 'preview_workers', 'preview_pending',
            'frame_width_px', 'preview_width_px', 'preview_bitrate_kbps', 'preview_gop_frames',
            'preview_encode_threads', 'preview_decode_threads', 'decode_wait_s',
            'frame_timeout_s', 'preview_timeout_s')},
        'frame_cache_entries': (int, 0, None),
        'host': (str, None, None), 'port': (int, 0, 65535),
        'frame_quality': (int, 2, 31), 'preview_crf': (int, 0, 63),
        'map_max_points': (int, 1, 50000),
    },
    'export': {
        'python': (str, None, None),
        'fps': (int, 1, None),
        'lerobot_version': (str, None, None),
        'gripper_action_close_threshold': (float, 0.0, 1.0),
        'action_shift_frames': (int, 0, None),
        'image_size_px': (int, 2, None),
        'max_linear_speed_m_s': (float, 0.0, None),
        'max_angular_speed_deg_s': (float, 0.0, None),
    },
    'app': {
        'host': (str, None, None), 'port': (int, 0, 65535),
    },
}


def _validate(kind: str, values: dict, *, complete: bool = False) -> None:
    schema = SCHEMA[kind]
    if not isinstance(values, dict):
        raise ValueError(f'{kind} 需要键值映射')
    unknown = values.keys() - schema.keys()
    if unknown:
        raise ValueError(f'{kind} 未知配置项：{sorted(unknown, key=str)}')
    if complete and values.keys() != schema.keys():
        raise ValueError(f'{kind} 缺少配置项：{sorted(schema.keys() - values.keys())}')
    for key, value in values.items():
        expected, lower, upper = schema[key]
        if kind == 'export' and key in ('image_size_px', 'max_linear_speed_m_s', 'max_angular_speed_deg_s') and value is None:
            continue
        allow_empty = kind == 'export' and key == 'python'
        blank_str = expected is str and ((value != '' and not value.strip()) if allow_empty else not value.strip())
        valid_type = (type(value) in (int, float) and math.isfinite(value)) if expected is float else (type(value) is expected)
        if (not valid_type or blank_str
                or lower is not None and value < lower or upper is not None and value > upper):
            raise ValueError(f'{kind}.{key} 无效：{value!r}；类型 {expected.__name__}，范围 {lower}..{upper}')
    if complete and kind == 'viewer' and values['preview_pending'] < values['preview_workers']:
        raise ValueError('viewer.preview_pending 必须 ≥ preview_workers（包含正在运行的任务）')
    if kind == 'runtime' and 'video_hwaccel' in values and values['video_hwaccel'] not in RUNTIME_VIDEO_HWACCELS:
        raise ValueError(f'runtime.video_hwaccel 无效：{values["video_hwaccel"]!r}；可选 {RUNTIME_VIDEO_HWACCELS}')
    if kind == 'viewer' and 'preview_width_px' in values and values['preview_width_px'] % 2:
        raise ValueError('viewer.preview_width_px 必须是偶数（YUV420 编码要求）')
    if kind == 'export':
        if 'lerobot_version' in values and values['lerobot_version'] not in EXPORT_LEROBOT_VERSIONS:
            raise ValueError(f'export.lerobot_version 无效：{values["lerobot_version"]!r}；可选 {EXPORT_LEROBOT_VERSIONS}')
        if 'gripper_action_close_threshold' in values and not (0.0 < values['gripper_action_close_threshold'] < 1.0):
            raise ValueError('export.gripper_action_close_threshold 必须在 (0, 1) 内')
        if 'image_size_px' in values and values['image_size_px'] is not None and values['image_size_px'] % 2:
            raise ValueError('export.image_size_px 必须是偶数（YUV420 编码要求）')
        if 'max_linear_speed_m_s' in values and values['max_linear_speed_m_s'] is not None and values['max_linear_speed_m_s'] <= 0.0:
            raise ValueError('export.max_linear_speed_m_s 必须大于 0 或为 null')
        if 'max_angular_speed_deg_s' in values and values['max_angular_speed_deg_s'] is not None and values['max_angular_speed_deg_s'] <= 0.0:
            raise ValueError('export.max_angular_speed_deg_s 必须大于 0 或为 null')


@dataclass(frozen=True)
class Settings:
    values: MappingProxyType
    origins: MappingProxyType
    sources: tuple[str, ...]

    def report(self) -> dict:
        return dict(values=dict(self.values), origins=dict(self.origins), sources=list(self.sources),
                    precedence=['project_defaults', 'environment', 'command_line'])


def load(kind: str, *, directory: Path | None = None, environment=None, overrides=None, origins=None) -> Settings:
    """显式加载用于启动/测试；常规消费者使用 current()，不在逐帧路径读文件。"""
    environment = os.environ if environment is None else environment
    directory = DIRECTORY if directory is None else directory
    if kind not in SCHEMA:
        raise ValueError(f'未知配置类别：{kind}')
    override_origins = origins or {}
    values, origins, sources = {}, {}, []
    inherited = json.loads(environment.get(SNAPSHOT_ENV, '{}'))
    if kind in inherited:
        snapshot = inherited[kind]
        values, origins, sources = dict(snapshot['values']), dict(snapshot['origins']), list(snapshot['sources'])
    else:
        path = directory / f'{kind}.yaml'
        try:
            values = _read_yaml(path)
            _validate(kind, values, complete=True)
        except (OSError, ValueError, YAMLError) as error:
            raise ValueError(f'无法加载配置 {path}：{error}') from error
        origins = {key: str(path) for key in values}
        sources = [str(path)]
        if kind == 'storage' and environment.get('UMI_DATA_ROOT'):
            values['data_root'] = environment['UMI_DATA_ROOT'].strip()
            origins['data_root'] = 'environment:UMI_DATA_ROOT'
        if kind == 'runtime' and 'UMI_OPENCV_THREADS' in environment:
            try:
                values['opencv_threads'] = int(environment['UMI_OPENCV_THREADS'])
            except ValueError as error:
                raise ValueError('UMI_OPENCV_THREADS 必须是正整数') from error
            origins['opencv_threads'] = 'environment:UMI_OPENCV_THREADS'
        if kind == 'runtime' and environment.get('UMI_VIDEO_HWACCEL'):
            values['video_hwaccel'] = environment['UMI_VIDEO_HWACCEL'].strip()
            origins['video_hwaccel'] = 'environment:UMI_VIDEO_HWACCEL'
        if kind == 'export' and environment.get('UMI_EXPORT_PYTHON'):
            values['python'] = environment['UMI_EXPORT_PYTHON']
            origins['python'] = 'environment:UMI_EXPORT_PYTHON'
    if overrides:
        _validate(kind, overrides)
        values.update(overrides)
        origins.update({key: override_origins.get(key, f'command_line:--{key.replace("_", "-")}')
                        for key in overrides})
    _validate(kind, values, complete=True)
    for key, (expected, _, _) in SCHEMA[kind].items():
        if expected is float and key in values and type(values[key]) is int:
            values[key] = float(values[key])
    return Settings(MappingProxyType(values), MappingProxyType(origins), tuple(sources))


def resolve_export_python(configured_python: str, *, fallback_python: str | None = None) -> str:
    """Resolve export.python without dereferencing virtualenv interpreter symlinks."""
    raw = configured_python.strip()
    if not raw:
        return fallback_python or 'python3'
    if raw.startswith('~/'):
        return str(Path(raw).expanduser())
    if '/' in raw and not Path(raw).is_absolute():
        return os.path.normpath(str(PROJECT_ROOT / raw))
    return raw


def resolve_data_root(data_root: str | None = None) -> Path:
    raw = values('storage')['data_root'] if data_root is None else data_root
    root = Path(raw).expanduser()
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    return root.resolve()


def resolve_raw_root(data_root: str | None = None) -> Path:
    return resolve_data_root(data_root) / 'raw'


def resolve_tasks_root(data_root: str | None = None) -> Path:
    return resolve_data_root(data_root) / 'tasks'


def resolve_datasets_root(data_root: str | None = None) -> Path:
    return resolve_data_root(data_root) / 'datasets'


def resolve_task_input(raw: str | Path, *, tasks_root: Path | None = None) -> Path:
    """Resolve either an explicit filesystem path or a `<task>[/<batch>[/<take>]]` shorthand under `tasks_root`."""
    text = str(raw)
    candidate = Path(text).expanduser()
    if candidate.is_absolute() or candidate.exists():
        return candidate
    if text.startswith(('./', '../')) or text in ('.', '..'):
        return candidate
    root = resolve_tasks_root() if tasks_root is None else tasks_root
    under_tasks = root / candidate
    if under_tasks.exists() or root.exists():
        return under_tasks
    return candidate


@lru_cache(maxsize=None)
def current(kind: str) -> Settings:
    return load(kind)


def values(kind: str) -> MappingProxyType:
    return current(kind).values


def child_environment(environment=None, *, kinds=('runtime',)) -> dict:
    """将已加载配置带入子进程；子进程不重新读取运行期间修改的本机文件。"""
    result = dict(os.environ if environment is None else environment)
    inherited = json.loads(result.get(SNAPSHOT_ENV, '{}'))
    for kind in kinds:
        inherited[kind] = current(kind).report()
    result[SNAPSHOT_ENV] = json.dumps(inherited, ensure_ascii=False)
    return result


def cpu_ranges(cores: str) -> tuple[range, ...]:
    """Parse the shared --cores syntax without choosing an affinity policy."""
    selected = []
    try:
        for part in cores.split(','):
            bounds = [int(value) for value in part.split('-')]
            if len(bounds) == 1:
                bounds.append(bounds[0])
            if len(bounds) != 2 or not 0 <= bounds[0] <= bounds[1]:
                raise ValueError
            selected.append(range(bounds[0], bounds[1] + 1))
    except ValueError:
        raise ValueError('--cores 需要 CPU 编号或范围，例如 0-3,8-11') from None
    return tuple(selected)


def available_cpus(cores: str = '') -> list[int]:
    available = set(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else set(range(os.cpu_count() or 2))
    if cores:
        selected = cpu_ranges(cores)
        available = {cpu for cpu in available if any(cpu in group for group in selected)}
        if not available:
            raise ValueError('--cores 未包含当前进程可用的 CPU')
    return sorted(available)


def calibration_workers(requested=None, cores: str = '') -> int:
    n = len(available_cpus(cores))
    if requested is not None:
        if type(requested) is not int or requested < 1:
            raise ValueError('--workers 必须为正整数')
        return min(requested, n)
    config = values('runtime')
    return max(1, min(config['calibration_max_workers'], n - config['calibration_reserved_cpus']))


def execution_report(*, cores: str = '', workers=None, jobs: int | None = None, calibration: bool = False) -> dict:
    config = values('runtime')
    resolved_jobs = config['solve_jobs'] if jobs is None else jobs
    cpus = available_cpus(cores)
    return dict(runtime=current('runtime').report(),
        resources=dict(available_cpus=cpus, cpu_count=len(cpus), jobs=resolved_jobs,
            calibration_workers=calibration_workers(workers, cores),
            decode_threads=config['decode_threads'],
            video_hwaccel=config['video_hwaccel'],
            opencv_threads=config['calibration_opencv_threads' if calibration else 'opencv_threads'],
            calibration_bag_threads=min(config['calibration_bag_threads'], calibration_workers(workers, cores)),
            dual_arm_eligible=resolved_jobs == 1 and len(cpus) >= 2 * config['arm_min_cpus']))


def dual_arm_mode_label(resources: dict) -> str:
    """说明双手调度方式及其原因。"""
    if resources['dual_arm_eligible']:
        return '单任务内双手并行'
    if resources['jobs'] > 1:
        return '单任务内顺序处理左右手'
    return 'CPU 不足，单任务内顺序处理左右手'


def summary(*, cores: str = '', workers=None, jobs: int | None = None, calibration: bool = False) -> str:
    report = execution_report(cores=cores, workers=workers, jobs=jobs, calibration=calibration)
    resources = report['resources']
    budget = (f'，标定线程预算 {resources["calibration_workers"]}' if calibration else
              f'，{dual_arm_mode_label(resources)}')
    suffix = '' if calibration else '；完整来源见 --show-config'
    return ('配置：operations/runtime.yaml'
            + f'；可用 CPU {resources["cpu_count"]}，任务并发 {resources["jobs"]}，'
            f'解码线程 {resources["decode_threads"]}，OpenCV {resources["opencv_threads"]}'
            + budget + suffix)
