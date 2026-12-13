#!/usr/bin/env bash
# umi-app.sh：本地 UMI 数据流水线工作台（归档预览 → 轨迹求解 → 3D 抽检排除 → 增量导出，后台作业队列）。
#
# 常用命令（完整参数运行 ./umi-app.sh --help）：
#   ./umi-app.sh [--host 0.0.0.0] [--port 9090]
#   ./umi-app.sh --show-config
#
# 环境变量：UMI_DATA_ROOT、UMI_APP_CACHE、UMI_APP_PYTHON、UMI_DEPS；默认配置见 config/operations/app.yaml。
set -euo pipefail

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/tools/insv_organizer/src:$PROJECT_ROOT/tools/umi_app/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_EXECUTABLE=${UMI_APP_PYTHON:-$DEPENDENCY_ROOT/env/bin/python}
if [ -z "${UMI_APP_PYTHON:-}" ] && [ ! -x "$PYTHON_EXECUTABLE" ]; then
  PYTHON_EXECUTABLE=python3
fi
exec "$PYTHON_EXECUTABLE" -m umi_app "$@"
