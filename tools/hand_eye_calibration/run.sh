#!/usr/bin/env bash
# 独立手眼标定启动脚本（光心 ↔ 法兰，不依赖 umi.* 或 tcp_camera.json）。
# 可直接修改下方变量后运行 `bash tools/hand_eye_calibration/run.sh`，终端传入的同名参数会覆盖下方预设。
set -euo pipefail

INSV_PATH=""          # 必填：X3 360 4K60 原始 .insv 视频路径
POSES_CSV=""          # 必填：机械臂停顿实测法兰位姿 CSV 路径
OUTPUT_DIR=""         # 必填：输出目录（flange_camera.json、report.txt、overlays/）
TAG_SIZE_MM="24.0"    # X3 标定板单格黑框边长（mm），默认 24.0
CALIB_JSON=""         # 留空自动按 .insv 序列号查已安装 front 实测 KB4 内参
DROP_POSES=""         # 可选：剔除异常姿态 pose_id，逗号分隔，如 "3,15"
FRAMES_PER_WINDOW=""  # 留空默认 5（每段静止窗中间抽检帧数）
DETECT_UPSCALE=""     # 留空默认 1.0（标定板较远/较小时可设 2.0）
MIN_STATIC_S=""       # 留空默认 1.2（IMU 静止窗口最短时长秒）
GYRO_THRESH=""        # 留空默认 0.04（IMU 静止判定陀螺仪均值阈值 rad/s）
TIME_OFFSET=""        # 留空自动按停顿间隔对齐；需要手动覆写时填 video_s - csv_s
MAX_PNP_RMSE=""       # 留空默认 5.0（单帧 PnP 过滤阈值 px）
EXTRA_ARGS=()

args=()
if [[ -n $INSV_PATH ]]; then args+=(--insv "$INSV_PATH"); fi
if [[ -n $POSES_CSV ]]; then args+=(--poses-csv "$POSES_CSV"); fi
if [[ -n $OUTPUT_DIR ]]; then args+=(--output "$OUTPUT_DIR"); fi
if [[ -n $TAG_SIZE_MM ]]; then args+=(--tag-size-mm "$TAG_SIZE_MM"); fi
if [[ -n $CALIB_JSON ]]; then args+=(--calib "$CALIB_JSON"); fi
if [[ -n $DROP_POSES ]]; then args+=(--drop-poses "$DROP_POSES"); fi
if [[ -n $FRAMES_PER_WINDOW ]]; then args+=(--frames-per-window "$FRAMES_PER_WINDOW"); fi
if [[ -n $DETECT_UPSCALE ]]; then args+=(--detect-upscale "$DETECT_UPSCALE"); fi
if [[ -n $MIN_STATIC_S ]]; then args+=(--min-static-s "$MIN_STATIC_S"); fi
if [[ -n $GYRO_THRESH ]]; then args+=(--gyro-thresh "$GYRO_THRESH"); fi
if [[ -n $TIME_OFFSET ]]; then args+=(--time-offset "$TIME_OFFSET"); fi
if [[ -n $MAX_PNP_RMSE ]]; then args+=(--max-pnp-rmse "$MAX_PNP_RMSE"); fi

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)

if [[ -n ${HAND_EYE_PYTHON-} ]]; then
  PYTHON_BIN="$HAND_EYE_PYTHON"
elif [[ -x "$PROJECT_ROOT/.deps/env/bin/python" ]]; then
  PYTHON_BIN="$PROJECT_ROOT/.deps/env/bin/python"
else
  PYTHON_BIN="python3"
fi

exec "$PYTHON_BIN" "$SCRIPT_DIR/calibrate_hand_eye.py" "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
