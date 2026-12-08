#!/usr/bin/env bash
# 独立手眼标定启动脚本（光心 ↔ 法兰，不依赖 umi.* 或 tcp_camera.json）。
# 用法：填写下方 INPUT_DIR 后执行 `bash tools/hand_eye_calibration/run.sh`，或直接传目录：
#   bash tools/hand_eye_calibration/run.sh /path/to/hand_eye_data
set -euo pipefail

INPUT_DIR="/home/zijianwang/umi_data_collection/tools/hand_eye_calibration/recording_left_PAR3"     # 放有 1 个 .insv 和 1 个 .csv 的数据目录
OUTPUT_DIR=""    # 留空默认输出到 <INPUT_DIR>/hand_eye_out_<录像名>
DROP_POSES=""    # 可选：按 report.txt 建议剔除离群姿态，如 "3,15"
TAG_SIZE_MM=""   # 留空默认 24.0（与 X3 标定板一致）
CALIB_JSON=""    # 留空自动按 .insv 序列号查已安装 front 实测内参

args=()
if [[ -n $INPUT_DIR ]]; then args+=("$INPUT_DIR"); fi
if [[ -n $OUTPUT_DIR ]]; then args+=(--output "$OUTPUT_DIR"); fi
if [[ -n $DROP_POSES ]]; then args+=(--drop-poses "$DROP_POSES"); fi
if [[ -n $TAG_SIZE_MM ]]; then args+=(--tag-size-mm "$TAG_SIZE_MM"); fi
if [[ -n $CALIB_JSON ]]; then args+=(--calib "$CALIB_JSON"); fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEPS_DIR="${UMI_DEPS:-$(cd -- "$SCRIPT_DIR/../.." && pwd)/.deps}"
if [[ -n ${UMI_PY-} ]]; then
  PYTHON_BIN="$UMI_PY"
elif [[ -n ${HAND_EYE_PYTHON-} ]]; then
  PYTHON_BIN="$HAND_EYE_PYTHON"
elif [[ -x "$DEPS_DIR/env/bin/python" ]]; then
  PYTHON_BIN="$DEPS_DIR/env/bin/python"
else
  PYTHON_BIN="python3"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/calibrate_hand_eye.py" "${args[@]}" "$@"
