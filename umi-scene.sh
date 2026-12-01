#!/usr/bin/env bash
# 重建场景轨迹。留空的变量使用 umi-scene 的默认值。
set -euo pipefail

SCENE_PATHS=()     # 如 ("scenes/my scene/batch_001" "scenes/another_scene")
JOBS="4"            # 并发任务数
BACKEND=""         # auto、scene_map、poster_vio 或 poster_independent
CORES=""           # 如 0-7 或 0-3,8
DRY_RUN=0          # 填 1 只预检，不写入产物
FORCE=0            # 填 1 强制重算
AUTO_EXPORT=0      # 填 1 在运行完成后按 config/operations/export.yaml 自动导出到 exports/<场景>_<批次>
EXPORT_OUTPUT=""   # 可选：覆盖默认导出目录（填写后自动开启导出）
EXTRA_ARGS=()      # 如 (--json)

# umi-scene.sh：读取批次配置与原片，自动完成同步、按需建图、轨迹求解与结果发布。
#
# 用法:
#   ./umi-scene.sh <路径> [路径 ...] [选项]    （向下兼容 ./umi-scene.sh run <路径> [选项]）
#
# 参数:
#   路径 ...                      一个或多个场景、批次或任务路径
#   --jobs N                      同时处理的任务并发数，默认 1（多任务批量处理可调大，如 --jobs 4）
#   --backend MODE                单次覆盖批次与任务后端（auto / scene_map / poster_vio / poster_independent）
#   --force                       沿实际执行路径强制重算同步、地图和轨迹
#   --cores SPEC                  限制算法子进程可用 CPU，例如 0-7 或 0-3,8
#   --expert-config YAML          指定本次专家算法配置覆盖文件（覆盖顺序见 config/README.md）
#   --json                        以结构化 JSON 输出运行结果、状态或配置
#   -v, --verbose                 展开终端任务阶段日志和全部总结明细
#   --export                      运行完成后按 config/operations/export.yaml 自动导出（默认导到 exports/<场景>_<批次>）
#   --export-output 目录          覆盖默认自动导出目标目录（指定后自动开启导出；失败任务跳过、仅导出成功双手任务）
#   --export-repo-id ID           自动导出的数据集标识，默认 <repo_id_namespace>/<目录名>（需配合 --export 或 --export-output）
#   --export-fps N                自动导出帧率，正整数（默认读 config/operations/export.yaml）
#   --export-lerobot-version VER  自动导出的 LeRobot 数据集版本：v2.1 或 v3.0（默认读 config/operations/export.yaml）
#   --export-pose-target TARGET   自动导出的位姿参考系：g2_flange 或 tcp（默认读 config/operations/export.yaml）
#   --status                      查看已记录的地图和任务状态（与 --show-config / --dry-run 互斥）
#   --show-config                 查看生效配置及各项来源（与 --status / --dry-run 互斥）
#   --dry-run                     检查输入并列出运行计划，不写入产物（与 --status / --show-config 互斥）
#   -h, --help                    显示完整帮助
#
# 示例:
#   ./umi-scene.sh scenes/test_shelf/20261109_002
#   ./umi-scene.sh scenes/test_shelf/20261109_002 --export
#   ./umi-scene.sh scenes/test_shelf --jobs 4 --cores 0-31
#   ./umi-scene.sh scenes/test_shelf/20261109_002 --force
#   ./umi-scene.sh scenes/test_shelf/20261109_002 --dry-run
#   ./umi-scene.sh scenes/test_shelf/20261109_002 --status
#   ./umi-scene.sh scenes/test_shelf/20261109_002 --show-config --json
#
# 环境变量 / 文档:
#   UMI_DEPS               覆盖依赖目录（默认 .deps）
#   UMI_PY                 覆盖基础 Python 解释器
#   UMI_EXPORT_PYTHON      单次覆盖 config/operations/export.yaml 中的 LeRobot Python 解释器
#   套件与标定来源见 hardware/kits/README.md，批次策略写入 collection.yaml，导出默认值见 config/operations/export.yaml；
#   操作说明见 docs/03-场景配置与运行.md，完整参数见 docs/命令行参数.md，参数解析在 umi/apps/scene.py。

args=()
# Python 仅在首参数识别旧子命令 run，因此先传入它，再传预设和其余参数。
if [[ ${1-} == run ]]; then
  args+=(run)
  shift
fi
args+=("${SCENE_PATHS[@]}")
if [[ -n $JOBS ]]; then args+=(--jobs "$JOBS"); fi
if [[ -n $BACKEND ]]; then args+=(--backend "$BACKEND"); fi
if [[ -n $CORES ]]; then args+=(--cores "$CORES"); fi
if [[ $DRY_RUN == 1 ]]; then args+=(--dry-run); fi
if [[ $FORCE == 1 ]]; then args+=(--force); fi
if [[ $AUTO_EXPORT == 1 ]]; then args+=(--export); fi
if [[ -n $EXPORT_OUTPUT ]]; then args+=(--export-output "$EXPORT_OUTPUT"); fi

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
if [ ! -f "$DEPENDENCY_ROOT/env.sh" ]; then
  echo "还没安装：先运行 bash $PROJECT_ROOT/install.sh" >&2
  exit 2
fi

if [[ -z ${_UMI_CALLER_PYTHON3-} ]] && command -v python3 >/dev/null 2>&1; then
  export _UMI_CALLER_PYTHON3=$(command -v python3)
fi

source "$DEPENDENCY_ROOT/env.sh"
export UMI_PY=${UMI_PY:-$DEPENDENCY_ROOT/env/bin/python}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$UMI_PY" -m umi.apps.scene "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
