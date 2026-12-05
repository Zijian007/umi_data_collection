#!/usr/bin/env bash
# umi-eval.sh：从双板 X3 INSV 原片提取前镜头 AprilGrid 真值并评测重建后端光心精度。
#
# 常用命令（完整参数运行 ./umi-eval.sh --help）：
#   ./umi-eval.sh <video.insv> [--backend poster_vio|all] [--front-map] [--dry-run]
#
# 环境变量：UMI_DEPS（默认 .deps）、UMI_PY；实现见 umi/apps/eval.py。
set -euo pipefail

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
if [ ! -f "$DEPENDENCY_ROOT/env.sh" ]; then
  echo "还没安装：先运行 bash $PROJECT_ROOT/install.sh" >&2
  exit 2
fi

source "$DEPENDENCY_ROOT/env.sh"
export UMI_PY=${UMI_PY:-$DEPENDENCY_ROOT/env/bin/python}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$UMI_PY" -m umi.apps.eval "$@"
