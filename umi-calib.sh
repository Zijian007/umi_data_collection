#!/usr/bin/env bash
# umi-calib.sh：相机标定、录完快检、底座标签外参与设备管理。
#
# 常用命令（详细参数运行 ./umi-calib.sh <子命令> --help）：
#   ./umi-calib.sh precheck <日期或front/rear目录...>          录完 10 秒快检原片质量（含 dual/ 与放串防呆）
#   ./umi-calib.sh run <日期或front/rear目录...> [--install]   一键求解、dual 双板精修、成对验收并安装
#   ./umi-calib.sh joint <日期目录> [dual.insv] [--install]    单独运行双 AprilGrid 联合精修并安装
#   ./umi-calib.sh verify <C段.insv>                           用 C 段复查已有工作镜头标定
#   ./umi-calib.sh install <目录|结果目录|历史版本ID>           安装最新验收结果（自动优先双板精修），或按版本 ID 回滚
#   ./umi-calib.sh devices [--kit KIT] [--all]                  查看当前生效标定（--all 展开历史归档）
#
# 维护命令：base-tag / recheck / uninstall / check
# 环境变量：UMI_DEPS（默认 .deps）、UMI_PY（覆盖 Python）；详见 docs/02-相机标定.md 与 docs/命令行参数.md。
set -euo pipefail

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
exec "$UMI_PY" -m umi.apps.calib "$@"
