#!/usr/bin/env bash
# 独立手眼标定启动脚本（光心 ↔ 法兰，不依赖 umi.* 或 tcp_camera.json）。
# 用法：
#   1) 填写下方变量后直接执行：
#      bash tools/hand_eye_calibration/run.sh                 # 仅标定并生成报告
#      bash tools/hand_eye_calibration/run.sh --install       # 验收通过（PASS/WARN）后自动注册到设备档案
#   2) 命令行直接传数据目录（会覆盖下方 INPUT_DIR）：
#      bash tools/hand_eye_calibration/run.sh /path/to/hand_eye_data [--drop-poses 21,22] [--install]
#   3) 标定完成后若未加 --install，可随时单独补装并查看状态：
#      ./umi-calib.sh install <输出目录>/flange_camera.json
#      ./umi-calib.sh devices
set -euo pipefail

INPUT_DIR="/home/zijianwang/umi_data_collection/tools/hand_eye_calibration/recording_left_844T"     # 放有 1 个 .insv 和 1 个 .csv 的数据目录
OUTPUT_DIR=""    # 留空默认输出到 <INPUT_DIR>/hand_eye_out_<录像名>
DROP_POSES=""    # 可选：按 report.txt 建议剔除离群姿态，如 "21,22"
TAG_SIZE_MM=""   # 留空默认 24.0（与 X3 标定板一致）
CALIB_JSON=""    # 留空自动按 .insv 序列号查已安装 front 实测内参
ARM=""           # 可选备注："left" 或 "right"（仅写入元数据，不限制套件绑定）
INSTALL=0        # 1 = 验收通过（PASS/WARN）后自动调用 umi-calib.sh install 注册到设备档案；0 = 仅标定不注册

has_positional=0
skip_next=0
for arg in "$@"; do
  if (( skip_next )); then
    skip_next=0
    continue
  fi
  case "$arg" in
    --output|--drop-poses|--tag-size-mm|--calib|--arm) skip_next=1 ;;
    -*) ;;
    *) has_positional=1 ;;
  esac
done

args=()
if (( ! has_positional )) && [[ -n $INPUT_DIR ]]; then args+=("$INPUT_DIR"); fi
if [[ -n $OUTPUT_DIR ]]; then args+=(--output "$OUTPUT_DIR"); fi
if [[ -n $DROP_POSES ]]; then args+=(--drop-poses "$DROP_POSES"); fi
if [[ -n $TAG_SIZE_MM ]]; then args+=(--tag-size-mm "$TAG_SIZE_MM"); fi
if [[ -n $CALIB_JSON ]]; then args+=(--calib "$CALIB_JSON"); fi
if [[ -n $ARM ]]; then args+=(--arm "$ARM"); fi
if [[ "$INSTALL" == "1" || "$INSTALL" == "true" ]]; then args+=(--install); fi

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
