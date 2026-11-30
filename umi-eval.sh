#!/usr/bin/env bash
# 评测轨迹重建精度。留空的变量使用 umi-eval 的默认值。
set -euo pipefail

VIDEO=""           # 双板 X3 的 INSV 原片路径
BACKENDS=()        # 如 (poster_vio poster_independent)
KIT=""             # 如 kit_001
OUTPUT_DIR=""      # 评测输出目录
DRY_RUN=0          # 填 1 只检查输入与评测计划
EXTRA_ARGS=()      # 如 (--tag-size-mm 24 --json)

# umi-eval.sh：从双板 X3 INSV 原片提取前镜头 AprilGrid 真值并评测重建后端光心精度。
#
# 用法:
#   ./umi-eval.sh <video.insv> [选项]
#
# 参数:
#   video.insv             双板 X3 3840×1920 INSV 原片（工作镜头看 AprilGrid，环境镜头看海报）
#   --backend NAME [...]   待评测后端，可多选（poster_vio / poster_independent / poster_vio_front_map / auto / all），默认 poster_vio
#   --front-map            便捷开关：将待测列表中的 poster_vio 切换为开启前图融合（poster_vio_front_map）
#   --kit KIT              指定 hardware/kits/ 下的套件名称；省略时按录像相机序列号自动匹配（多候选优先 rear: measured）
#   --arm {left,right}     指定使用手；省略时按相机序列号自动匹配
#   --poster-layout JSON   环境海报布局 JSON 路径，默认项目海报 hardware/environment_poster/environment_poster.json
#   --tag-size-mm MM       AprilGrid 单个标签黑框实测边长（mm），默认 24
#   --reference PATH       指定已有前镜头 AprilGrid PnP 参考文件（.npz / .jsonl），跳过提取
#   --ref-hz HZ            自动提取前镜头 AprilGrid 参考真值的采样频率（Hz），默认 10
#   --align-window-s SEC   前段刚体对齐窗口（秒），默认 5
#   --out DIR              评测输出目录，默认 umi_traj_out/dualboard_eval_<录像名>
#   --cores SPEC           限制重建子进程可用 CPU，例如 0-7 或 0-3,8
#   --workers N            前镜头 AprilGrid 检测线程数，正整数，默认按 runtime.yaml
#   --expert-config YAML   额外专家 YAML 覆盖配置
#   --force                强制重跑重建后端（仍可复用参考真值）
#   --force-reference      强制重新提取前镜头 AprilGrid 参考真值
#   --dry-run              只校验输入、套件匹配与评测计划，不解码视频或运行重建
#   --json                 仅向 stdout 输出结构化 JSON 评测报告（过程日志输出到 stderr）
#   -h, --help             显示完整帮助
#
# 示例:
#   ./umi-eval.sh VID_20261128_160534_00_005.insv
#   ./umi-eval.sh VID_20261128_160534_00_005.insv --backend all
#   ./umi-eval.sh VID_20261128_160534_00_005.insv --front-map
#   ./umi-eval.sh VID_20261128_160534_00_005.insv --reference umi_traj_out/zupt_dualboard_20261128_160534/reference.jsonl
#   ./umi-eval.sh VID_20261128_160534_00_005.insv --dry-run
#
# 环境变量 / 文档:
#   UMI_DEPS               覆盖依赖目录（默认 .deps）
#   UMI_PY                 覆盖基础 Python 解释器
#   参数解析在 umi/apps/eval.py，评分实现在 umi/evaluation.py。

args=()
if [[ -n $VIDEO ]]; then args+=("$VIDEO"); fi
if [[ ${#BACKENDS[@]} -gt 0 ]]; then args+=(--backend "${BACKENDS[@]}"); fi
if [[ -n $KIT ]]; then args+=(--kit "$KIT"); fi
if [[ -n $OUTPUT_DIR ]]; then args+=(--out "$OUTPUT_DIR"); fi
if [[ $DRY_RUN == 1 ]]; then args+=(--dry-run); fi

SCRIPT_PATH=$(readlink -f -- "${BASH_SOURCE[0]}")
PROJECT_ROOT=${SCRIPT_PATH%/*}
DEPENDENCY_ROOT=${UMI_DEPS:-$PROJECT_ROOT/.deps}
if [ ! -f "$DEPENDENCY_ROOT/env.sh" ]; then
  echo "还没安装：先运行 bash $PROJECT_ROOT/install.sh" >&2
  exit 2
fi

source "$DEPENDENCY_ROOT/env.sh"
export UMI_PY=${UMI_PY:-$DEPENDENCY_ROOT/env/bin/python}
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$UMI_PY" -m umi.apps.eval "${args[@]}" "${EXTRA_ARGS[@]}" "$@"
