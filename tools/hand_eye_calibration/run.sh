#!/usr/bin/env bash
# 独立手眼标定启动脚本（光心 ↔ 法兰，透传参数至 calibrate_hand_eye.py）。
# 常用用法:
#   bash tools/hand_eye_calibration/run.sh --help
#   bash tools/hand_eye_calibration/run.sh --insv vid.insv --poses-csv poses.csv --output out/
# 可选环境变量: UMI_DEPS（默认仓库 .deps），UMI_PY（显式指定 Python 解释器）
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DEPS_DIR="${UMI_DEPS:-$(cd -- "$SCRIPT_DIR/../.." && pwd)/.deps}"
PYTHON_BIN="${UMI_PY:-python3}"
if [ -z "${UMI_PY:-}" ] && [ -x "$DEPS_DIR/env/bin/python" ]; then
    PYTHON_BIN="$DEPS_DIR/env/bin/python"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/calibrate_hand_eye.py" "$@"
