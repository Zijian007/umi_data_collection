#!/usr/bin/env bash
# umi-organize.sh：整理 INSV 原片并按相机套件归档为采集批次。
#
# 常用命令（完整参数运行 ./umi-organize.sh --help）：
#   ./umi-organize.sh
#   ./umi-organize.sh --inbox /path/to/raw --scene <场景名> --instruction "<指令>" --kit <套件1,套件2> -y
#   ./umi-organize.sh config check [--inbox ... --scene ... --kit ...]
#   ./umi-organize.sh web
#
# 环境变量：UMI_ORGANIZE_PYTHON、UMI_DEPS；默认配置见 tools/insv_organizer/app.yaml。
set -euo pipefail

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
TOOL_ROOT="$PROJECT_ROOT/tools/insv_organizer"

if [ -d "$DEPENDENCY_ROOT/env/bin" ]; then
  export PATH="$DEPENDENCY_ROOT/env/bin:$PATH"
fi
export PYTHONPATH="$TOOL_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_EXECUTABLE=${UMI_ORGANIZE_PYTHON:-$DEPENDENCY_ROOT/env/bin/python}
if [ -z "${UMI_ORGANIZE_PYTHON:-}" ] && [ ! -x "$PYTHON_EXECUTABLE" ]; then
  PYTHON_EXECUTABLE=python3
fi
exec "$PYTHON_EXECUTABLE" -m insv_organizer "$@"
