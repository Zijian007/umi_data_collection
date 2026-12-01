#!/usr/bin/env bash
# 导出 LeRobot 数据集。默认值在 config/operations/export.yaml，环境变量 UMI_EXPORT_PYTHON 可单次覆盖解释器。
set -euo pipefail

INPUTS=("/home/zijianwang/umi_data_collection/scenes/test_basket")           # 如 ("scenes/my scene/batch_001")
OUTPUT_DIR=""       # 留空按 export.yaml 默认导到 exports/<场景>_<批次>
REPO_ID=""          # 留空默认 <repo_id_namespace>/<目录名>（如 local/my_scene_batch_001）
FPS=""              # 留空使用 config/operations/export.yaml 的 fps
LEROBOT_VERSION=""  # 留空使用 config/operations/export.yaml 的 lerobot_version
POSE_TARGET=""      # 留空使用 config/operations/export.yaml 的 pose_target
IMAGE_SIZE=""       # 留空使用 config/operations/export.yaml 的 image_size（偶数边长，如 224）
EXTRA_ARGS=()

# umi-export.sh：将已发布的双手轨迹和视频导出到本地 LeRobot 数据集。
#
# 用法:
#   ./umi-export.sh <路径> [路径 ...] [选项]
#   ./umi-export.sh --show-config
#
# 参数:
#   路径 ...               一个或多个已发布的场景、采集批次、take 或 results 目录
#   --output 目录          新的本地数据集目录（默认按 config/operations/export.yaml 的 output_root/<场景>_<批次> 推导）
#   --repo-id ID           本地 LeRobot 数据集标识（默认 <repo_id_namespace>/<目录名>）
#   --fps N                导出帧率，正整数（默认读 config/operations/export.yaml）
#   --lerobot-version VER  目标 LeRobot 数据集格式版本（v2.1 / v3.0，默认读 config/operations/export.yaml）
#   --pose-target TARGET   导出位姿参考系：g2_flange（对齐 G2 左右法兰）或 tcp（原始夹爪 TCP）
#   --image-size N         可选导出视频正方形边长，大于 0 的偶数（默认读 config/operations/export.yaml）
#   --show-config          只输出生效导出配置 JSON 并退出
#   -h, --help             显示完整帮助
#
# 示例:
#   ./umi-export.sh scenes/test_shelf/20261109_002
#   ./umi-export.sh scenes/test_shelf/20261109_002 --output exports/custom --repo-id team/custom
#   ./umi-export.sh --show-config
#
# 环境变量 / 文档:
#   UMI_EXPORT_PYTHON      单次覆盖 config/operations/export.yaml 中的 LeRobot Python 解释器
#   默认值与操作说明见 config/operations/export.yaml、docs/04-结果查看与导出.md，参数解析在 umi/apps/export.py。

args=("${INPUTS[@]}")
if [[ -n $OUTPUT_DIR ]]; then args+=(--output "$OUTPUT_DIR"); fi
if [[ -n $REPO_ID ]]; then args+=(--repo-id "$REPO_ID"); fi
if [[ -n $FPS ]]; then args+=(--fps "$FPS"); fi
if [[ -n $LEROBOT_VERSION ]]; then args+=(--lerobot-version "$LEROBOT_VERSION"); fi
if [[ -n $POSE_TARGET ]]; then args+=(--pose-target "$POSE_TARGET"); fi
if [[ -n $IMAGE_SIZE ]]; then args+=(--image-size "$IMAGE_SIZE"); fi

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

resolve_export_python() {
  if [[ -n ${UMI_EXPORT_PYTHON-} ]]; then
    printf '%s\n' "$UMI_EXPORT_PYTHON"
    return
  fi
  local cfg="$PROJECT_ROOT/config/operations/export.yaml" line raw=""
  if [[ -f $cfg ]]; then
    while IFS= read -r line || [[ -n $line ]]; do
      line=${line%$'\r'}
      if [[ $line =~ ^python:[[:space:]]*(.*)$ ]]; then
        raw=${BASH_REMATCH[1]}
        raw=${raw#"${raw%%[![:space:]]*}"}
        if [[ $raw == \"* ]]; then
          raw=${raw#\"}
          raw=${raw%%\"*}
        elif [[ $raw == \'* ]]; then
          raw=${raw#\'}
          raw=${raw%%\'*}
        else
          raw=${raw%%#*}
          raw=${raw%"${raw##*[![:space:]]}"}
        fi
        break
      fi
    done < "$cfg"
  fi
  if [[ -z $raw ]]; then
    printf '%s\n' "python3"
  elif [[ $raw == ~/* ]]; then
    printf '%s\n' "$HOME/${raw#~/}"
  elif [[ $raw == */* && $raw != /* ]]; then
    printf '%s\n' "$PROJECT_ROOT/$raw"
  else
    printf '%s\n' "$raw"
  fi
}

EXPORT_PYTHON=$(resolve_export_python)
exec "$EXPORT_PYTHON" -m umi.apps.export "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
