#!/usr/bin/env bash
# 运行相机或夹爪标定命令。填写预设时，先选子命令。
set -euo pipefail

COMMAND=""        # 如 run、verify、devices
INPUTS=()         # 按子命令填写位置参数，如 ("hardware/calibration_runs/my camera/front")
TAG_SIZE_MM=""    # 标定板黑框边长，单位毫米
INTRINSICS=""     # run 的内参来源，measured 或 factory
OUTPUT_DIR=""     # 对应子命令的 --out
DRY_RUN=0         # run 或 verify 填 1 只预检
EXTRA_ARGS=()     # 如 devices 的 (--kit kit_001 --json)

# umi-calib.sh：工作/环境镜头标定、标定板验证、夹爪标签检测与设备管理。
#
# 用法:
#   ./umi-calib.sh <子命令> [参数] [选项]
#
# 日常操作子命令:
#   run <front|rear目录>          从 A/B/C/D 四段原片求解、验收并对照工厂参数
#     --intrinsics {measured,factory}  内参来源（默认 measured）；--install  验收通过后写入档案
#     --tag-size-mm MM                 标定板黑框实测边长 mm（默认 24）；--out DIR  输出目录基名
#     --cores SPEC / --workers N / --recompute / --keep-work / --expert-config YAML / --show-config / --dry-run
#   verify <C段.insv>              用 C 段录像复查已有工作镜头标定（不生成新参数）
#     --tag-size-mm MM / --out DIR / --cores SPEC / --workers N / --recompute / --keep-work / --expert-config YAML / --show-config / --dry-run
#   install <结果目录|rear.json>  安装通过验收的 front/rear 标定（--serial SERIAL / --allow-rejected）
#   devices                       只读检查各镜头当前参数与套件来源（--kit KIT / --require-rear / --json）
#
# 维护与诊断子命令:
#   joint <session目录> <dual_board.insv>  离线联合标定工作/环境镜头空间外参（--out DIR 必填；--cache / --poster-layout / --workers）
#   recheck <完整结果目录>        按新验收规则重评已有报告（--expert-config YAML）
#   retire <序列号>               停用一台相机
#   check                         检查标定组件与板布局文件是否就绪
#   preview-width <video.insv>    生成标签框、ID 和像素距离叠加 MP4（--out / --roi L T R B / --contrast G）
#   detect-width <video.insv>     固定 ROI 检测输出 30 Hz CSV 与叠加 MP4（--roi / --hz / --out / --video-out | --no-video / --benchmark / --contrast G）
#
# 示例:
#   ./umi-calib.sh run /path/to/front --tag-size-mm 24 --install
#   ./umi-calib.sh verify /path/to/C.insv --tag-size-mm 24
#   ./umi-calib.sh devices --kit kit_001
#   ./umi-calib.sh detect-width recording.insv --roi 600 980 1350 1250 --contrast 2
#   ./umi-calib.sh run --help        # 查看任意子命令完整帮助：./umi-calib.sh <子命令> --help
#
# 环境变量 / 文档:
#   UMI_DEPS                      覆盖依赖目录（默认 .deps）
#   UMI_PY                        覆盖基础 Python 解释器
#   运行预算默认值见 config/operations/runtime.yaml，夹爪标签尺寸在 kit 的 tag_distance JSON 配置；
#   详细操作见 docs/02-相机与夹爪标定.md，完整参数见 docs/命令行参数.md，入口代码在 umi/apps/calib.py。

args=()
if [[ -n $COMMAND ]]; then args+=("$COMMAND"); fi
args+=("${INPUTS[@]}")
if [[ -n $TAG_SIZE_MM ]]; then args+=(--tag-size-mm "$TAG_SIZE_MM"); fi
if [[ -n $INTRINSICS ]]; then args+=(--intrinsics "$INTRINSICS"); fi
if [[ -n $OUTPUT_DIR ]]; then args+=(--out "$OUTPUT_DIR"); fi
if [[ $DRY_RUN == 1 ]]; then args+=(--dry-run); fi

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
if [ ! -f "$DEPENDENCY_ROOT/env.sh" ]; then
  echo "还没安装运行环境：先运行 bash $PROJECT_ROOT/install.sh" >&2
  exit 2
fi

source "$DEPENDENCY_ROOT/env.sh"
if [ -z "${UMI_PY:-}" ] && [ -x "$DEPENDENCY_ROOT/calib_env/bin/python" ]; then
  export UMI_PY="$DEPENDENCY_ROOT/calib_env/bin/python"
else
  export UMI_PY=${UMI_PY:-$DEPENDENCY_ROOT/env/bin/python}
fi
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$UMI_PY" -m umi.apps.calib "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
