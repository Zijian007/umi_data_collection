#!/usr/bin/env bash
# umi-view.sh：本地 UMI 三维轨迹、姿态和视频同步查看器。
#
# 常用命令（完整参数运行 ./umi-view.sh --help）：
#   ./umi-view.sh [<任务名或目录>] [--host 0.0.0.0] [--port 9092]
#   ./umi-view.sh --show-config
#
# 环境变量：UMI_DATA_ROOT、UMI_VIEW_PYTHON、UMI_DEPS；默认配置见 config/operations/viewer.yaml。
set -euo pipefail

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_EXECUTABLE=${UMI_VIEW_PYTHON:-$DEPENDENCY_ROOT/env/bin/python}
if [ -z "${UMI_VIEW_PYTHON:-}" ] && [ ! -x "$PYTHON_EXECUTABLE" ]; then
  PYTHON_EXECUTABLE=python3
fi
exec "$PYTHON_EXECUTABLE" -m umi.viewer "$@"
