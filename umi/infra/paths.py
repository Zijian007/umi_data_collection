"""Canonical project paths shared by the runtime and artifact layers.

Keeping these defaults in one place makes the domain modules independent from
the repository layout.  Environment overrides remain explicit at the call
site, while the default project-relative locations stay identical.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / 'config'
HARDWARE_ROOT = PROJECT_ROOT / 'hardware'
ENVIRONMENT_POSTER_LAYOUT = (
    HARDWARE_ROOT / 'environment_poster/poster_1000x1500mm_7x11_tag100mm/poster_1000x1500mm_7x11_tag100mm.json'
)
GRIPPERS_ROOT = HARDWARE_ROOT / 'grippers'
DEFAULT_GRIPPER_CONFIG = GRIPPERS_ROOT / 'gripper.yaml'
KITS_ROOT = HARDWARE_ROOT / 'kits'
REGISTRY_ROOT = HARDWARE_ROOT / '.registry'
SCENES_ROOT = PROJECT_ROOT / 'scenes'
PACKAGE_ROOT = PROJECT_ROOT / 'umi'
SETUP_ROOT = PROJECT_ROOT / 'setup'
ORB_SETTINGS_ROOT = PACKAGE_ROOT / 'perception/assets/orb'


def deps_root(environment: Mapping[str, str] | None = None) -> Path:
    """Return the dependency root, honoring ``UMI_DEPS`` when provided."""
    environment = os.environ if environment is None else environment
    return Path(environment.get('UMI_DEPS') or PROJECT_ROOT / '.deps').expanduser()


def python_executable(environment: Mapping[str, str], *, default: str | None = None) -> str:
    if environment.get('UMI_PY'):
        return environment['UMI_PY']
    if default is not None:
        return default
    raise ValueError('缺少环境变量 UMI_PY；请通过项目命令入口启动')
