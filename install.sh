#!/usr/bin/env bash
# install.sh -- 一次性安装 X3 场景轨迹工具（umi-scene.sh）的全部依赖。
#
#   bash install.sh                        # 装到 ./.deps（约 5 GB，首次 15-40 分钟；检测到 NVIDIA GPU 自动加装 PyTorch CUDA）
#   bash install.sh --no-cuda              # 跳过可选的 PyTorch CUDA 安装，保持纯 CPU 依赖
#   bash install.sh --cuda                 # 强制安装 PyTorch CUDA 依赖
#   UMI_DEPS=/some/dir bash install.sh     # 装到别处
#   JOBS=8 bash install.sh                 # 限制编译并行数（默认 = CPU 核数）
#
# 不需要 sudo，不改系统：conda 包管理器（micromamba）、Python 3.11 + numpy/scipy/gtsam、FFmpeg、OpenCV、编译器，
# 以及从源码编译的 Pangolin + ORB-SLAM3，全部放在 <deps> 一个目录里。删掉这个目录就是卸载。
# 需要：Linux x86_64（aarch64 能装但未实测）、bash、curl、tar、能访问 github.com / conda.anaconda.org / pypi.org。
# 中途失败可以直接重跑，已完成的步骤会跳过；ORB-SLAM3 每次都会增量构建，以应用仓库更新的补丁。每一步的完整日志在 <deps>/logs/。
set -euo pipefail
CUDA_MODE=${UMI_CUDA:-auto}
for arg in "$@"; do
  case "$arg" in
    --cuda) CUDA_MODE=1 ;;
    --no-cuda) CUDA_MODE=0 ;;
    -h|--help)
      sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) echo "未知选项：$arg（支持 --cuda / --no-cuda / --help）" >&2; exit 2 ;;
  esac
done
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
T=$ROOT/setup/trajectory
DEPS=${UMI_DEPS:-$ROOT/.deps}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}
MAMBA_VERSION=2.9.0-0
mkdir -p "$DEPS/logs" "$DEPS/bin"
DEPS=$(cd "$DEPS" && pwd)
ENV=$DEPS/env
export MAMBA_ROOT_PREFIX=$DEPS/mamba
MM=$DEPS/bin/micromamba

step() { echo; echo "==== $* ===="; }
fail() { echo; echo "安装失败：$1"; [ -n "${2:-}" ] && [ -f "$2" ] && { echo "---- $2 的最后 30 行 ----"; tail -30 "$2"; }; exit 1; }
run_logged() {  # <log> <cmd...>  日志照写，同时打到屏幕。用 script 分配伪终端，micromamba / cmake 才会出进度条（重定向到文件时它们会静默）。
  local log=$1; shift
  echo "日志：$log"
  local rc=0
  if command -v script >/dev/null 2>&1; then
    script -q -e -f -c "$(printf '%q ' "$@")" "$log" || rc=$?
  else
    set +e
    "$@" 2>&1 | tee "$log"
    rc=${PIPESTATUS[0]}
    set -e
  fi
  [ "$rc" -eq 0 ] || fail "命令失败：$*" "$log"
}

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)  PLAT=linux-64;      MAMBA_SHA=366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3;;
  Linux-aarch64) PLAT=linux-aarch64; MAMBA_SHA=9f93b974adcb4d166996af969b6cd371287d1a3e52733704727884d9b74cb7a7;;
  *) fail "只支持 Linux（x86_64 / aarch64）；Windows 用户推荐在 WSL2（Ubuntu 22.04）中运行。";;
esac
for c in curl tar; do command -v $c > /dev/null || fail "缺少系统命令 $c（Ubuntu: sudo apt install $c）"; done

echo "安装到 $DEPS（平台 $PLAT，编译并行 $JOBS）"

step "1/5 micromamba $MAMBA_VERSION"
if [ ! -x "$MM" ] || ! echo "$MAMBA_SHA  $MM" | sha256sum -c --quiet - 2>/dev/null; then
  curl -fL --retry 3 --progress-bar -o "$MM.part" "https://github.com/mamba-org/micromamba-releases/releases/download/$MAMBA_VERSION/micromamba-$PLAT" \
    || fail "下载 micromamba 失败（需要能访问 github.com）"
  echo "$MAMBA_SHA  $MM.part" | sha256sum -c --quiet - || fail "micromamba 校验和不对（下载损坏或被替换）"
  mv "$MM.part" "$MM"; chmod +x "$MM"
fi
"$MM" --version

step "2/5 conda 环境（Python、FFmpeg、OpenCV、编译器等）"
# Skip only when Python is actually there: micromamba can exit 0 after Ctrl+C, so a marker
# file alone would make the next run skip this step with python missing.
if [ ! -x "$ENV/bin/python" ]; then
  rm -rf "$ENV"
  if [ "$PLAT" = linux-64 ]; then
    run_logged "$DEPS/logs/2_conda.log" "$MM" create -y -p "$ENV" --file "$T/env/linux-64.lock"
  else
    run_logged "$DEPS/logs/2_conda.log" "$MM" create -y -p "$ENV" -f "$T/env/environment.yml"
  fi
  [ -x "$ENV/bin/python" ] || fail "conda 环境没装完（多半是安装被 Ctrl+C 中断了）。直接再跑一次 bash install.sh" "$DEPS/logs/2_conda.log"
fi
"$ENV/bin/python" --version

step "3/5 pip：GTSAM、YAML 配置"
if ! "$ENV/bin/python" -c "import gtsam" 2>/dev/null; then
  run_logged "$DEPS/logs/3_pip.log" "$ENV/bin/python" -m pip install --no-cache-dir -r "$T/env/requirements.txt"
elif ! "$ENV/bin/python" -c "import ruamel.yaml" 2>/dev/null; then
  # 已有轨迹环境只补 YAML 解析器，保留当前已验证的 GTSAM。
  YAML_REQUIREMENT=$(sed -n '/^ruamel\.yaml==/p' "$T/env/requirements.txt")
  run_logged "$DEPS/logs/3_pip.log" "$ENV/bin/python" -m pip install --no-cache-dir "$YAML_REQUIREMENT"
fi
"$ENV/bin/python" -c "import gtsam, numpy, scipy, av, matplotlib, ruamel.yaml; print('gtsam ok, numpy', numpy.__version__, 'yaml', ruamel.yaml.__version__)"

WANT_CUDA=0
if [ "$CUDA_MODE" = "1" ]; then
  WANT_CUDA=1
elif [ "$CUDA_MODE" = "auto" ] && [ "$PLAT" = "linux-64" ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  WANT_CUDA=1
fi
if [ "$WANT_CUDA" = "1" ]; then
  if ! "$ENV/bin/python" -c "import torch; assert torch.cuda.is_available() or '$CUDA_MODE' == '1'" 2>/dev/null; then
    echo "检测到 NVIDIA GPU（或指定 --cuda），安装可选 PyTorch CUDA 支持（torch==2.12.1）..."
    run_logged "$DEPS/logs/3_torch_cuda.log" "$ENV/bin/python" -m pip install --no-cache-dir "torch==2.12.1"
  fi
  "$ENV/bin/python" -c "import torch; print('torch ok:', torch.__version__, 'cuda_available=', torch.cuda.is_available())"
else
  echo "跳过可选 PyTorch CUDA 安装（CUDA_MODE=$CUDA_MODE；无 GPU 时自动回退 CPU）"
fi

run_logged "$DEPS/logs/3_gtsam_factors.log" bash "$T/gtsam/build.sh" "$DEPS"

step "4/5 编译 Pangolin + ORB-SLAM3（首次 10-30 分钟；已装好时只做增量构建和自检）"
O=$DEPS/src/ORB_SLAM3
# 构建脚本自身可重入：已打的补丁和已编译的目标会跳过。每次都调用，
# 仓库更新的补丁和驱动才能进入已有安装。
JOBS=$JOBS run_logged "$DEPS/logs/4_build.log" "$MM" run -p "$ENV" bash "$T/orbslam3/build_orbslam3.sh" "$DEPS"
tail -4 "$DEPS/logs/4_build.log" 2>/dev/null || true

step "5/5 自检并发布环境文件"
staging=$(mktemp -d "$DEPS/.install-XXXXXX")
trap 'rm -rf -- "$staging"' EXIT
cat > "$staging/env.sh" <<EOF
# 由 install.sh 生成；umi-scene.sh 会自动 source。
export UMI_DEPS="$DEPS"
export PATH="$ENV/bin:\$PATH"
export UMI_PY="\${UMI_PY:-$ENV/bin/python}"
export ORB3_DIR="$O"
export ORB3_VOCAB="$O/Vocabulary/ORBvoc.txt"
export ORB3_EXTRA_LD="$ENV/lib:$DEPS/pangolin/lib"
export OMP_NUM_THREADS="\${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="\${OPENBLAS_NUM_THREADS:-4}"
export MPLCONFIGDIR="\${MPLCONFIGDIR:-\${TMPDIR:-/tmp}/umi-traj-mpl}"
EOF
(
  source "$staging/env.sh" &&
    PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" "$ENV/bin/python" -m umi.apps.check
) || fail "自检没通过（见上方检查结果）"
{
  echo "installed $(date -u +%FT%TZ)"
  echo "commit $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "${UMI_COMMIT:-unknown}")"
  echo "platform $PLAT micromamba $MAMBA_VERSION"
  sha256sum "$O/lib/libORB_SLAM3.so" "$O/Examples/Monocular-Inertial/x3_mono_slam" | sed 's|  .*/|  |'
} > "$staging/BUILD_INFO.txt"
mv -fT -- "$staging/BUILD_INFO.txt" "$DEPS/BUILD_INFO.txt"
mv -fT -- "$staging/env.sh" "$DEPS/env.sh"
echo
echo "安装完成。用法："
echo "  $ROOT/umi-scene.sh scenes/<场景>/<批次>"
