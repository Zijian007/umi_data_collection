#!/usr/bin/env bash
# 查看轨迹和视频。留空的变量使用 umi-view 的默认值。
set -euo pipefail

DATA_DIR=""        # 场景、批次、任务或 results 目录
HOST=""            # 如 127.0.0.1
PORT=""            # 填 0 自动选端口
SHOW_CONFIG=0      # 填 1 只显示生效配置
EXTRA_ARGS=()      # 其他命令行参数

# umi-view.sh：本地 UMI 三维轨迹、姿态和视频同步查看器。
#
# 用法:
#   ./umi-view.sh [数据目录] [选项]
#
# 参数:
#   数据目录               场景、批次、任务目录或单个 results 目录（默认扫描项目 scenes/）
#   --host HOST            监听地址，默认 config/operations/viewer.yaml 的 host（127.0.0.1）；远程访问可设 0.0.0.0
#   --port PORT            监听端口，默认 config/operations/viewer.yaml 的 port（9092）；0–65535，0 自动选空闲端口
#   --show-config          只输出生效启动配置 JSON，不扫描结果也不监听端口
#   -h, --help             显示完整帮助
#
# 示例:
#   ./umi-view.sh
#   ./umi-view.sh scenes/test_shelf --port 9092
#   ./umi-view.sh scenes/test_shelf --host 0.0.0.0 --port 0
#   ./umi-view.sh /path/to/take_001/results
#   ./umi-view.sh --show-config
#
# 环境变量 / 文档:
#   UMI_VIEW_PYTHON        覆盖查看器 Python 解释器（未安装 .deps 时回退 python3）
#   UMI_DEPS               覆盖依赖目录（默认 .deps）
#   查看器不读取算法 YAML；日常参数见 config/operations/viewer.yaml，
#   详细操作见 docs/04-结果查看与导出.md，完整参数见 docs/命令行参数.md，参数解析在 umi/viewer/server.py。

args=()
if [[ -n $DATA_DIR ]]; then args+=("$DATA_DIR"); fi
if [[ -n $HOST ]]; then args+=(--host "$HOST"); fi
if [[ -n $PORT ]]; then args+=(--port "$PORT"); fi
if [[ $SHOW_CONFIG == 1 ]]; then args+=(--show-config); fi

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

PYTHON_EXECUTABLE=${UMI_VIEW_PYTHON:-$DEPENDENCY_ROOT/env/bin/python}
if [ -z "${UMI_VIEW_PYTHON:-}" ] && [ ! -x "$PYTHON_EXECUTABLE" ]; then
  PYTHON_EXECUTABLE=python3
fi
exec "$PYTHON_EXECUTABLE" -m umi.viewer "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
