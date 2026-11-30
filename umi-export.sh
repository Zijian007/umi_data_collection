#!/usr/bin/env bash
# 导出 LeRobot 数据集。可通过 UMI_EXPORT_PYTHON 指定 LeRobot 环境。
set -euo pipefail

INPUTS=()           # 如 ("scenes/my scene/batch_001")
OUTPUT_DIR=""       # 必填，新建的数据集目录
REPO_ID=""          # 必填，如 local/shelf_pick
FPS=""              # 默认 30
LEROBOT_VERSION=""  # v2.1 或 v3.0
EXTRA_ARGS=()

# umi-export.sh：将已发布的双手轨迹和视频导出到本地 LeRobot 数据集。
#
# 用法:
#   ./umi-export.sh <路径> [路径 ...] --output <目录> --repo-id <命名空间/名称> [选项]
#
# 参数:
#   路径 ...               一个或多个已发布的采集批次、take 或 results 目录
#   --output 目录          （必填）导出的新本地数据集目录
#   --repo-id ID           （必填）本地 LeRobot 数据集标识（命名空间/名称，如 local/shelf_pick）
#   --fps N                导出帧率，正整数，默认 30
#   --lerobot-version VER  目标 LeRobot 数据集格式版本（v2.1 / v3.0），默认 v2.1
#   -h, --help             显示完整帮助
#
# 示例:
#   ./umi-export.sh scenes/test_shelf/20261109_002 --output exports/shelf_v21 --repo-id local/shelf
#   UMI_EXPORT_PYTHON=~/lerobot/.venv/bin/python ./umi-export.sh scenes/test_shelf/20261109_002 \
#     --output exports/shelf_v30 --repo-id local/shelf --fps 30 --lerobot-version v3.0
#
# 环境变量 / 文档:
#   UMI_EXPORT_PYTHON      指定安装了对应 LeRobot 版本的 Python 解释器（默认 python3）
#   导出说明见 docs/04-结果查看与导出.md，参数解析在 umi/apps/export.py。

args=("${INPUTS[@]}")
if [[ -n $OUTPUT_DIR ]]; then args+=(--output "$OUTPUT_DIR"); fi
if [[ -n $REPO_ID ]]; then args+=(--repo-id "$REPO_ID"); fi
if [[ -n $FPS ]]; then args+=(--fps "$FPS"); fi
if [[ -n $LEROBOT_VERSION ]]; then args+=(--lerobot-version "$LEROBOT_VERSION"); fi

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "${UMI_EXPORT_PYTHON:-python3}" -m umi.apps.export "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
