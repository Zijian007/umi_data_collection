#!/usr/bin/env bash
# umi-solve.sh：读取任务/批次配置与原片，自动完成同步、按需建图、轨迹求解与结果发布。
#
# 常用命令（完整参数运行 ./umi-solve.sh --help）：
#   ./umi-solve.sh <任务名或路径> [--jobs 4] [--export]
#   ./umi-solve.sh <任务名或路径> --status | --dry-run | --show-config
#
# 环境变量：UMI_DATA_ROOT、UMI_DEPS（默认 .deps）、UMI_PY、UMI_EXPORT_PYTHON；详见 docs/03-场景配置与运行.md。
set -euo pipefail

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
if [ ! -f "$DEPENDENCY_ROOT/env.sh" ]; then
  echo "还没安装：先运行 bash $PROJECT_ROOT/install.sh" >&2
  exit 2
fi

source "$DEPENDENCY_ROOT/env.sh"
if [ -z "${UMI_PY:-}" ] && [ -x "$DEPENDENCY_ROOT/calib_env/bin/python" ]; then
  export UMI_PY="$DEPENDENCY_ROOT/calib_env/bin/python"
else
  export UMI_PY=${UMI_PY:-$DEPENDENCY_ROOT/env/bin/python}
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$UMI_PY" -m umi.apps.solve "$@"
