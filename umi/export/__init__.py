"""从发布结果构建本地训练数据集。"""

from umi.export.defaults import default_export_output, default_repo_id
from umi.export.frames import DEFAULT_POSE_TARGET, POSE_TARGETS

DEFAULT_LEROBOT_VERSION = 'v2.1'
LEROBOT_VERSIONS = (DEFAULT_LEROBOT_VERSION, 'v3.0')

__all__ = [
    'DEFAULT_LEROBOT_VERSION',
    'DEFAULT_POSE_TARGET',
    'LEROBOT_VERSIONS',
    'POSE_TARGETS',
    'default_export_output',
    'default_repo_id',
]
