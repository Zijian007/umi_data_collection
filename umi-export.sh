#!/usr/bin/env bash
# umi-export.sh：将已发布的双手轨迹和视频导出到本地 LeRobot 数据集。
#
# 常用命令（完整参数运行 ./umi-export.sh --help）：
#   ./umi-export.sh scenes/<场景>/<批次> [--output DIR] [--repo-id ID]
#   ./umi-export.sh --show-config
#
# 环境变量：UMI_EXPORT_PYTHON（覆盖 config/operations/export.yaml 的解释器）；详见 docs/04-结果查看与导出.md。
set -euo pipefail

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [ -n "${UMI_EXPORT_PYTHON:-}" ]; then
  EXPORT_PYTHON=$UMI_EXPORT_PYTHON
else
  HELPER_PY=${UMI_DEPS:-$PROJECT_ROOT/.deps}/env/bin/python
  [ -x "$HELPER_PY" ] || HELPER_PY=python3
  EXPORT_PYTHON=$("$HELPER_PY" -c "from umi.config.operational_settings import load, resolve_export_python; print(resolve_export_python(load('export').values['python']))")
fi
exec "$EXPORT_PYTHON" -m umi.apps.export "$@"
