#!/usr/bin/env bash
# 独立手眼标定入口（光心 ↔ 法兰，详细参数见 --help）。
# 常用用法:
#   bash tools/hand_eye_calibration/run.sh --help
#   bash tools/hand_eye_calibration/run.sh --install
#   bash tools/hand_eye_calibration/run.sh /path/to/hand_eye_data [--drop-poses 21,22] [--install]
# 环境变量: UMI_DEPS（默认仓库 .deps）
set -euo pipefail

INPUT_DIR="/home/zijianwang/umi_data_collection/tools/hand_eye_calibration/recording_left_844T"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEPS_DIR="${UMI_DEPS:-$(cd -- "$SCRIPT_DIR/../.." && pwd)/.deps}"
PYTHON_BIN="python3"
if [[ -x "$DEPS_DIR/env/bin/python" ]]; then
  PYTHON_BIN="$DEPS_DIR/env/bin/python"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/calibrate_hand_eye.py" --default-input-dir "$INPUT_DIR" "$@"
