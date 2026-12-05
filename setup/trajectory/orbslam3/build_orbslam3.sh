#!/usr/bin/env bash
# build_orbslam3.sh <deps_dir>
#
# 编译 X3 轨迹工具用的 ORB-SLAM3（由 install.sh 在已激活的 conda 环境里调用，也可以单独重跑）：
#   1. Pangolin v0.6（ORB-SLAM3 链接需要；运行时不开窗口）  -> <deps>/pangolin
#   2. cheng-chi/ORB_SLAM3（UMI 用的 fork）@ b741dca3          -> <deps>/src/ORB_SLAM3
#   源码先从组织下的 fork 拉（Torbjorn-s-Apple-Americano/Pangolin、/ORB_SLAM3，2026-10-07 建，防止原仓库被删），
#   拉不到再退回原作者仓库；两种来源都按固定的提交号校验，所以编出来的是同一份代码。
#      + opencv47_aruco_api.patch（OpenCV >= 4.7 的 ArUco 接口）
#      + orbslam3_map_select.patch（环境变量 ORB_MAP_INDEX 选定位用的地图）
#      + orbslam3_offline_sync.patch（离线单目逐帧完成建图/闭环，避免调度影响结果）
#      + orbslam3_stable_order.patch（按稳定 ID 处理平分、观测和优化输入）
#      + orbslam3_relocalization_score.patch（重定位只累加当前帧已评分的共视邻居）
#      + orbslam3_tag_init.patch（标签已校正坐标的畸变向量显式清零）
#      + orbslam3_kb4_forward.patch（默认启用，修复前向 KB4 并限制 <=85° 射线）
#      + orbslam3_feature_parallel.patch（并行 ORB 层，初始化后跳过无用途标签检测）
#      + orbslam3_inprocess_localize.patch（建图结束后单进程缓存特征复用定位）
#      + orbslam3_pose_prior.patch（固定图重定位时用位姿初值投影匹配）
#      + orbslam3_gyro_tracking.patch（单目建图时用陀螺仪辅助旋转预测和跟踪验收）
#      + orbslam3_keypoint_mask.patch（非破坏性关键点级遮罩过滤，消除像素涂黑的伪边缘角点）
#      + orbslam3_aprilgrid_v2.patch（标定 AprilGrid v2 双格黑边检测与带尺度基线门控初始化）
#      + x3_mono_slam.cc（纯视觉单目驱动，逐帧写位姿）
#   产物：<deps>/src/ORB_SLAM3/lib/libORB_SLAM3.so、Examples/Monocular-Inertial/x3_mono_slam、Vocabulary/ORBvoc.txt
#
# 环境变量：JOBS（并行编译数，默认 nproc）、ORB3_MARCH（默认 native = 按本机 CPU；
#   要在别的 CPU 上复用同一份编译结果时设成 x86-64-v2 之类）。
# UMI_ORB_KB4_FORWARD 默认 1：启用已经验证的 KB4 前向域修复（<=85° 射线），
# 包括反投影、标签初始化、特征筛选及实际相机测试；不宣称完整 >180° 支持。
# 编译器、OpenCV、Eigen、Boost、OpenSSL、OpenGL 全部来自 conda 环境（$CONDA_PREFIX），不碰系统。
set -euo pipefail
DEPS=$(mkdir -p "${1:?deps dir}" && cd "$1" && pwd)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV=${CONDA_PREFIX:?run inside the activated conda env (install.sh does this)}
JOBS=${JOBS:-$(nproc 2>/dev/null || echo 4)}
MARCH=${ORB3_MARCH:-native}
SRC=$DEPS/src
mkdir -p "$SRC"

PANGOLIN_TAG=v0.6
PANGOLIN_COMMIT=dd801d244db3a8e27b7fe8020cd751404aa818fd
PANGOLIN_URLS=(https://github.com/Torbjorn-s-Apple-Americano/Pangolin.git https://github.com/stevenlovegrove/Pangolin.git)
ORB3_COMMIT=b741dca39015330ef4bcc3a85f89493503ade04b
ORB3_URLS=(https://github.com/Torbjorn-s-Apple-Americano/ORB_SLAM3.git https://github.com/cheng-chi/ORB_SLAM3.git)

clone_first() {  # <dest> <git clone args...> -- <url...>: try each url in turn
  local dest=$1; shift; local args=(); while [ "$1" != "--" ]; do args+=("$1"); shift; done; shift
  for u in "$@"; do
    rm -rf "$dest"
    if git -c advice.detachedHead=false clone -q "${args[@]}" "$u" "$dest"; then echo "  source: $u"; return 0; fi
    echo "  clone failed: $u -- trying the next source"
  done
  echo "could not clone from any source: $*"; return 1
}

copy_if_changed() {
  if ! cmp -s -- "$1" "$2"; then
    cp -- "$1" "$2"
  fi
}

# Compiler flags: everything (Pangolin, DBoW2, g2o, ORB-SLAM3, x3_mono_slam) is compiled as C++14
# (system gcc 9, whose default is C++14). GCC >= 11 and conda's activation flags default to C++17; mixing C++17 parts
# (DBoW2 / g2o / Pangolin) with the C++14 ORB-SLAM3 library breaks Eigen's aligned allocation across the boundary and the
# mapper dies with "double free or corruption" right after map initialisation. conda's other defaults (-march=nocona,
# -O2, _FORTIFY_SOURCE, ...) are dropped as well; only the env's header / library paths are kept (the fork adds -O3 -march=native).
export CFLAGS="-isystem $ENV/include"
export CXXFLAGS="-std=c++14 -isystem $ENV/include"
export CPPFLAGS=""
export LDFLAGS="-L$ENV/lib -Wl,-rpath,$ENV/lib -Wl,-rpath-link,$ENV/lib"
CMAKE_COMMON=(-DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$ENV" -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX")

# ---------- 1. Pangolin ----------
if [ ! -f "$DEPS/pangolin/lib/cmake/Pangolin/PangolinConfig.cmake" ]; then
  echo "[pangolin] clone $PANGOLIN_TAG"
  clone_first "$SRC/Pangolin" --depth 1 --branch "$PANGOLIN_TAG" -- "${PANGOLIN_URLS[@]}"
  got=$(git -C "$SRC/Pangolin" rev-parse HEAD)
  [ "$got" = "$PANGOLIN_COMMIT" ] || { echo "Pangolin $PANGOLIN_TAG is $got, expected $PANGOLIN_COMMIT"; exit 1; }
  # GCC >= 11 不再间接包含 <limits>；v0.6 的 colour.h 用到了 std::numeric_limits
  grep -q '#include <limits>' "$SRC/Pangolin/include/pangolin/gl/colour.h" || \
    sed -i 's|#include <stdexcept>|#include <stdexcept>\n#include <limits>|' "$SRC/Pangolin/include/pangolin/gl/colour.h"
  # 不要视频/图像格式/Python/示例，只要 GL 显示部分
  cmake -S "$SRC/Pangolin" -B "$SRC/Pangolin/build" "${CMAKE_COMMON[@]}" -DCMAKE_INSTALL_PREFIX="$DEPS/pangolin" \
    -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_TOOLS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PYPANGOLIN_MODULE=OFF \
    -DBUILD_PANGOLIN_FFMPEG=OFF -DBUILD_PANGOLIN_LIBPNG=OFF -DBUILD_PANGOLIN_LIBJPEG=OFF -DBUILD_PANGOLIN_LIBTIFF=OFF \
    -DBUILD_PANGOLIN_LIBOPENEXR=OFF -DBUILD_PANGOLIN_ZSTD=OFF -DBUILD_PANGOLIN_LZ4=OFF -DBUILD_PANGOLIN_LIBDC1394=OFF \
    -DBUILD_PANGOLIN_LIBUVC=OFF -DBUILD_PANGOLIN_LIBREALSENSE=OFF -DBUILD_PANGOLIN_LIBREALSENSE2=OFF -DBUILD_PANGOLIN_OPENNI=OFF \
    -DBUILD_PANGOLIN_OPENNI2=OFF -DBUILD_PANGOLIN_DEPTHSENSE=OFF -DBUILD_PANGOLIN_TELICAM=OFF -DBUILD_PANGOLIN_PLEORA=OFF \
    -DBUILD_PANGOLIN_TOON=OFF -DBUILD_PANGOLIN_V4L=OFF -DBUILD_PANGOLIN_VIDEO=OFF
  cmake --build "$SRC/Pangolin/build" -j "$JOBS"
  cmake --install "$SRC/Pangolin/build"
else
  echo "[pangolin] already built"
fi

# ---------- 2. ORB-SLAM3 (UMI fork) ----------
O=$SRC/ORB_SLAM3
if [ ! -f "$O/.umi_patched" ]; then
  echo "[orbslam3] clone $ORB3_COMMIT"
  clone_first "$O" -- "${ORB3_URLS[@]}"
  git -C "$O" -c advice.detachedHead=false checkout -q "$ORB3_COMMIT"
  # git apply (git comes with the conda env) instead of patch(1): a bare ubuntu:22.04 image has no `patch`
  git -C "$O" apply "$HERE/opencv47_aruco_api.patch"
  git -C "$O" apply "$HERE/orbslam3_map_select.patch"
  mkdir -p "$O/Examples/Monocular"
  # 可执行文件落在 Examples/Monocular-Inertial（fork 的 CMakeLists 末尾的 RUNTIME 目录）
  printf '\nadd_executable(x3_mono_slam\nExamples/Monocular/x3_mono_slam.cc)\ntarget_link_libraries(x3_mono_slam ${PROJECT_NAME})\n' >> "$O/CMakeLists.txt"
  if [ "$MARCH" != native ]; then
    sed -i "s/-march=native/-march=$MARCH/g" "$O/CMakeLists.txt" "$O/Thirdparty/DBoW2/CMakeLists.txt" "$O/Thirdparty/g2o/CMakeLists.txt"
  fi
  touch "$O/.umi_patched"
fi

# Existing installations must also receive driver and lifecycle updates.
for PATCH_NAME in orbslam3_offline_sync.patch orbslam3_stable_order.patch orbslam3_relocalization_score.patch; do
  if git -C "$O" apply --check "$HERE/$PATCH_NAME" 2>/dev/null; then
    git -C "$O" apply "$HERE/$PATCH_NAME"
  elif ! git -C "$O" apply --reverse --check "$HERE/$PATCH_NAME"; then
    echo "$PATCH_NAME conflicts with this source; inspect changes before rebuilding." >&2
    exit 1
  fi
done
copy_if_changed "$HERE/x3_mono_slam.cc" "$O/Examples/Monocular/x3_mono_slam.cc"
copy_if_changed "$HERE/offline_sync_check.cc" "$O/Examples/Monocular/offline_sync_check.cc"
copy_if_changed "$HERE/stable_order_check.cc" "$O/Examples/Monocular/stable_order_check.cc"
if ! grep -q 'add_executable(umi_offline_check' "$O/CMakeLists.txt"; then
  printf '\nadd_executable(umi_offline_check Examples/Monocular/offline_sync_check.cc)\ntarget_link_libraries(umi_offline_check ${PROJECT_NAME})\n' >> "$O/CMakeLists.txt"
fi
if ! grep -q 'add_executable(umi_stable_check' "$O/CMakeLists.txt"; then
  printf '\nadd_executable(umi_stable_check Examples/Monocular/stable_order_check.cc)\ntarget_link_libraries(umi_stable_check ${PROJECT_NAME})\n' >> "$O/CMakeLists.txt"
fi

APRILGRID_V2_PATCH="$HERE/orbslam3_aprilgrid_v2.patch"
APRILGRID_V2_APPLIED=0
if git -C "$O" apply --reverse --check "$APRILGRID_V2_PATCH" 2>/dev/null; then
  APRILGRID_V2_APPLIED=1
fi

# Both forward and legacy optics need a zero distortion vector for rectified tags.
if git -C "$O" apply --check "$HERE/orbslam3_tag_init.patch" 2>/dev/null; then
  git -C "$O" apply "$HERE/orbslam3_tag_init.patch"
elif [ "$APRILGRID_V2_APPLIED" -eq 0 ] && ! git -C "$O" apply --reverse --check "$HERE/orbslam3_tag_init.patch"; then
  echo 'Tag initialization patch conflicts with this source; inspect changes before rebuilding.' >&2
  exit 1
fi

KB4_TARGETS=()
FORWARD=${UMI_ORB_KB4_FORWARD:-1}
if [ "$FORWARD" = 1 ]; then
  if git -C "$O" apply --check "$HERE/orbslam3_kb4_forward.patch" 2>/dev/null; then
    git -C "$O" apply "$HERE/orbslam3_kb4_forward.patch"
  elif [ "$APRILGRID_V2_APPLIED" -eq 0 ] && ! git -C "$O" apply --reverse --check "$HERE/orbslam3_kb4_forward.patch"; then
    echo 'KB4 forward patch conflicts with this source; inspect changes before rebuilding.' >&2
    exit 1
  fi
  copy_if_changed "$HERE/kb4_bearing.h" "$O/include/CameraModels/kb4_bearing.h"
  copy_if_changed "$HERE/kb4_camera_check.cc" "$O/Examples/Monocular/kb4_camera_check.cc"
  if ! grep -q 'add_executable(umi_kb4_check' "$O/CMakeLists.txt"; then
    printf '\nadd_executable(umi_kb4_check Examples/Monocular/kb4_camera_check.cc)\ntarget_link_libraries(umi_kb4_check ${PROJECT_NAME})\n' >> "$O/CMakeLists.txt"
  fi
  KB4_TARGETS=(umi_kb4_check)
elif [ -f "$O/include/CameraModels/kb4_bearing.h" ]; then
  echo 'This source contains the KB4 forward patch. Enable UMI_ORB_KB4_FORWARD=1 or use a separate clean dependency directory for legacy optics.' >&2
  exit 1
fi

if ! grep -q 'UMI_KB4_FORWARD_ENABLED' "$O/CMakeLists.txt"; then
  printf '\ntarget_compile_definitions(x3_mono_slam PRIVATE UMI_KB4_FORWARD=$<BOOL:${UMI_KB4_FORWARD_ENABLED}>)\n' >> "$O/CMakeLists.txt"
fi

KEYPOINT_MASK_PATCH="$HERE/orbslam3_keypoint_mask.patch"
KEYPOINT_MASK_APPLIED=0
if [ "$APRILGRID_V2_APPLIED" -eq 1 ] || git -C "$O" apply --reverse --check "$KEYPOINT_MASK_PATCH" 2>/dev/null; then
  KEYPOINT_MASK_APPLIED=1
fi

PERFORMANCE_PATCH="$HERE/orbslam3_feature_parallel.patch"
if git -C "$O" apply --check "$PERFORMANCE_PATCH" 2>/dev/null; then
  git -C "$O" apply "$PERFORMANCE_PATCH"
elif [ "$KEYPOINT_MASK_APPLIED" -eq 0 ] && ! git -C "$O" apply --reverse --check "$PERFORMANCE_PATCH"; then
  echo 'Feature extraction patch conflicts with this source; inspect changes before rebuilding.' >&2
  exit 1
fi
copy_if_changed "$HERE/feature_extraction_check.cc" "$O/Examples/Monocular/feature_extraction_check.cc"
if ! grep -q 'add_executable(umi_feature_check' "$O/CMakeLists.txt"; then
  printf '\nadd_executable(umi_feature_check Examples/Monocular/feature_extraction_check.cc)\ntarget_link_libraries(umi_feature_check ${PROJECT_NAME} OpenMP::OpenMP_CXX)\n' >> "$O/CMakeLists.txt"
fi

INPROCESS_PATCH="$HERE/orbslam3_inprocess_localize.patch"
if git -C "$O" apply --check "$INPROCESS_PATCH" 2>/dev/null; then
  git -C "$O" apply "$INPROCESS_PATCH"
elif [ "$KEYPOINT_MASK_APPLIED" -eq 0 ] && ! git -C "$O" apply --reverse --check "$INPROCESS_PATCH"; then
  echo 'In-process localization patch conflicts with this source; inspect changes before rebuilding.' >&2
  exit 1
fi

POSE_PRIOR_PATCH="$HERE/orbslam3_pose_prior.patch"
if git -C "$O" apply --check "$POSE_PRIOR_PATCH" 2>/dev/null; then
  git -C "$O" apply "$POSE_PRIOR_PATCH"
elif ! git -C "$O" apply --reverse --check "$POSE_PRIOR_PATCH"; then
  echo 'Localization pose prior patch conflicts with this source; inspect changes before rebuilding.' >&2
  exit 1
fi

GYRO_TRACKING_PATCH="$HERE/orbslam3_gyro_tracking.patch"
if git -C "$O" apply --check "$GYRO_TRACKING_PATCH" 2>/dev/null; then
  git -C "$O" apply "$GYRO_TRACKING_PATCH"
elif [ "$KEYPOINT_MASK_APPLIED" -eq 0 ] && ! git -C "$O" apply --reverse --check "$GYRO_TRACKING_PATCH"; then
  echo 'Gyro-aided mapping patch conflicts with this source; inspect changes before rebuilding.' >&2
  exit 1
fi

if [ "$KEYPOINT_MASK_APPLIED" -eq 0 ]; then
  if git -C "$O" apply --check "$KEYPOINT_MASK_PATCH" 2>/dev/null; then
    git -C "$O" apply "$KEYPOINT_MASK_PATCH"
  elif ! git -C "$O" apply --reverse --check "$KEYPOINT_MASK_PATCH"; then
    echo 'Keypoint mask patch conflicts with this source; inspect changes before rebuilding.' >&2
    exit 1
  fi
fi

if [ "$APRILGRID_V2_APPLIED" -eq 0 ]; then
  if git -C "$O" apply --check "$APRILGRID_V2_PATCH" 2>/dev/null; then
    git -C "$O" apply "$APRILGRID_V2_PATCH"
  elif ! git -C "$O" apply --reverse --check "$APRILGRID_V2_PATCH"; then
    echo 'AprilGrid v2 patch conflicts with this source; inspect changes before rebuilding.' >&2
    exit 1
  fi
fi

if [ ! -f "$O/Thirdparty/DBoW2/lib/libDBoW2.so" ]; then
  echo "[orbslam3] DBoW2"
  cmake -S "$O/Thirdparty/DBoW2" -B "$O/Thirdparty/DBoW2/build" "${CMAKE_COMMON[@]}" -DOpenCV_DIR="$ENV/lib/cmake/opencv4"
  cmake --build "$O/Thirdparty/DBoW2/build" -j "$JOBS"
fi
if [ ! -f "$O/Thirdparty/g2o/lib/libg2o.so" ]; then
  echo "[orbslam3] g2o"
  cmake -S "$O/Thirdparty/g2o" -B "$O/Thirdparty/g2o/build" "${CMAKE_COMMON[@]}" -DEigen3_DIR="$ENV/share/eigen3/cmake"
  cmake --build "$O/Thirdparty/g2o/build" -j "$JOBS"
fi
echo "[orbslam3] library + x3_mono_slam"
# 独立的只读图集导出器；同步源文件，已安装环境重跑时也能增加此目标。
copy_if_changed "$HERE/export_atlas.cc" "$O/Examples/Monocular/export_atlas.cc"
if ! grep -q 'add_executable(umi_export_atlas' "$O/CMakeLists.txt"; then
  printf '\nadd_executable(umi_export_atlas Examples/Monocular/export_atlas.cc)\ntarget_link_libraries(umi_export_atlas ${PROJECT_NAME})\n' >> "$O/CMakeLists.txt"
fi
cmake -S "$O" -B "$O/build" "${CMAKE_COMMON[@]}" -DOpenCV_DIR="$ENV/lib/cmake/opencv4" \
  -DEigen3_DIR="$ENV/share/eigen3/cmake" -DPangolin_DIR="$DEPS/pangolin/lib/cmake/Pangolin" \
  -DUMI_KB4_FORWARD_ENABLED="$FORWARD"
cmake --build "$O/build" -j "$JOBS" --target ORB_SLAM3 x3_mono_slam umi_export_atlas umi_offline_check umi_stable_check umi_feature_check "${KB4_TARGETS[@]}"
"$O/Examples/Monocular-Inertial/umi_stable_check"
OMP_WAIT_POLICY=PASSIVE "$O/Examples/Monocular-Inertial/umi_feature_check"
if [ "${#KB4_TARGETS[@]}" -gt 0 ]; then
  "$O/Examples/Monocular-Inertial/umi_kb4_check"
fi

if [ ! -f "$O/Vocabulary/ORBvoc.txt" ]; then
  echo "[orbslam3] vocabulary"
  tar -xzf "$O/Vocabulary/ORBvoc.txt.tar.gz" -C "$O/Vocabulary"
fi
CHECK_LOG="$O/build/offline_sync_check.log"
timeout 60 "$O/Examples/Monocular-Inertial/umi_offline_check" "$O/Vocabulary/ORBvoc.txt" \
  "$HERE/offline_sync_check.yaml" > "$CHECK_LOG" 2>&1 || { cat "$CHECK_LOG"; exit 1; }
# ORB's settings reader can exit(0) on invalid settings: require the completion marker too.
grep -q '^offline lifecycle: .*PASS$' "$CHECK_LOG" || { cat "$CHECK_LOG"; exit 1; }
sha256sum "$O/lib/libORB_SLAM3.so" "$O/Examples/Monocular-Inertial/x3_mono_slam" "$O/Vocabulary/ORBvoc.txt" | sed 's|  .*/|  |'
echo BUILD_ORBSLAM3_DONE
