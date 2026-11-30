#!/usr/bin/env bash
# 统一测试与质量检查入口
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

DEPS_DIR="${UMI_DEPS:-$ROOT_DIR/.deps}"
TEST_PY=python3
for candidate in "$DEPS_DIR/calib_env/bin/python" "$DEPS_DIR/env/bin/python"; do
    if [ -x "$candidate" ]; then
        TEST_PY="$candidate"
        break
    fi
done

RUN_CHECKS=0
RUN_UNIT=1
RUN_JS=1
RUN_QUICK=0
TEST_TARGETS=()
TEST_JOBS="${UMI_TEST_JOBS:-8}"

# Quick targets select individual classes from the same modules as the full suite.
QUICK_TESTS=(
    test_calibration.BagConversionTests test_calibration.CalibrationDirectoryTests
    test_calibration.BoardLayoutTests test_calibration.CoverageMetricTests
    test_calibration.Kb4Tests test_calibration.SolverLogTests
    test_calibration.GravityEvidenceTests test_calibration.TimeComparisonTests test_calibration.TimeValidityTests
    test_configuration.OperationalSettingsTests test_configuration.CollectionDefaultsTests
    test_scene_configuration.SceneConfigurationTests test_scene_configuration.KitTests
    test_scene_configuration.TaskConfigurationTests test_scene_configuration.EffectiveConfigurationTests
    test_platform.DocumentationContractsTests test_platform.SharedBoundaryTests
    test_platform.CodeRevisionTests test_platform.FileHashTests
    test_scene.AudioSyncTests test_collection.IngestTests
    test_maps.MapEpochTests test_maps.RecoveryTests test_maps.ReverseRuntimeTests
    test_fusion.FusionQualityTests test_fusion.FusionRegressionTests test_fusion.SamplingStabilityTests
    test_fusion.SharedAlignmentTests test_fusion.CoordinateContractTests
    test_poster.TagBoardTests
    test_poster_vio.PosterVioContractTests test_poster_vio.PosterVioFrontendTests
    test_poster_vio.PosterVioInitializationTests test_poster_vio.PosterVioRefinementTests
    test_poster_vio.FeatureGeometryTests test_poster_vio.SpecialistTaskTests
    test_poster_vio.BaseTagDetectionTests test_poster_vio.BaseTagWorkflowTests test_poster_vio.CrossCameraBaseTagTests
    test_perception.CameraFrameTests test_perception.CameraGeometryTests
    test_local_orb.VideoParametersTests
)

usage() {
    echo "用法: $0 [选项] | $0 --unit [测试模块或用例 ...]"
    echo ""
    echo "选项:"
    echo "  --unit       运行 Python 测试；可指定模块、模块.类或模块.类.方法"
    echo "  --quick      运行快速内循环测试；端到端建图/任务回归仍由 --unit 覆盖"
    echo "  --js         仅运行查看器前端测试 (node --test)"
    echo "  --checks     运行标定、场景依赖和 KB4 C++ 健康检查"
    echo "  --all        运行全部（单元测试 + 前端测试 + CLI 检查 + KB4 C++ 回归）"
    echo "  UMI_TEST_JOBS=N  无指定目标时并行运行 Python 测试模块，默认 8；设为 1 恢复串行"
    echo "  -h, --help   显示帮助信息"
    echo ""
    echo "示例: $0 --unit test_local_orb.ReconstructionTests test_calibration.InventoryTests"
}

if [ $# -gt 1 ] && [ "$1" != "--unit" ]; then
    usage >&2
    exit 2
fi

if [ $# -gt 0 ]; then
    case "$1" in
        --unit) RUN_JS=0; shift; TEST_TARGETS=("$@") ;;
        --quick) RUN_JS=0; RUN_QUICK=1; shift
            if [ $# -gt 0 ]; then
                echo "--quick 不接受额外测试目标；请使用 --unit 指定目标" >&2
                exit 2
            fi
            ;;
        --js) RUN_UNIT=0 ;;
        --checks) RUN_UNIT=0; RUN_JS=0; RUN_CHECKS=1 ;;
        --all) RUN_CHECKS=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "未知选项: $1" >&2; usage >&2; exit 2 ;;
    esac
fi

for test_target in "${TEST_TARGETS[@]}"; do
    if [[ "$test_target" == -* ]]; then
        echo "--unit 后请填写测试模块或用例，不接受其他选项：$test_target" >&2
        exit 2
    fi
done

echo "=================================================="
echo "          UMI Data Collection 统一测试"
echo "=================================================="

# 1. 主单元测试
if [ "$RUN_UNIT" -eq 1 ]; then
    echo ""
    if [ "$RUN_QUICK" -eq 1 ]; then
        echo "[快速] 运行数值、配置、时序和接口契约测试..."
        PYTHONPATH="$ROOT_DIR/tests${PYTHONPATH:+:$PYTHONPATH}" \
            "$TEST_PY" tests/run_parallel.py --jobs "$TEST_JOBS" "${QUICK_TESTS[@]}"
    elif [ ${#TEST_TARGETS[@]} -gt 0 ]; then
        echo "[单元] 运行指定测试..."
        PYTHONPATH="$ROOT_DIR/tests${PYTHONPATH:+:$PYTHONPATH}" \
            "$TEST_PY" -m unittest -q "${TEST_TARGETS[@]}"
    else
        echo "[单元] 运行主单元测试套件 (tests/)，并行 worker=$TEST_JOBS..."
        MODULES=(tests/test_*.py)
        MODULES=("${MODULES[@]##*/}")
        PYTHONPATH="$ROOT_DIR/tests${PYTHONPATH:+:$PYTHONPATH}" \
            "$TEST_PY" tests/run_parallel.py --jobs "$TEST_JOBS" "${MODULES[@]%.py}"
    fi
    echo "✓ 主单元测试通过"
fi

# 2. 前端查看器测试
if [ "$RUN_JS" -eq 1 ]; then
    echo ""
    echo "[前端] 运行三维查看器 JS 测试..."
    if command -v node >/dev/null 2>&1; then
        node --test tests/js/viewer.test.mjs
        echo "✓ 查看器前端测试通过"
    else
        echo "[-] 未安装 node，跳过查看器前端测试"
    fi
fi

# 3. CLI 运行时健康检查（可选）
if [ "$RUN_CHECKS" -eq 1 ]; then
    echo ""
    echo "[自检] 运行 CLI 运行时自检..."
    ./umi-calib.sh check
    (
        source "$DEPS_DIR/env.sh"
        PYTHONPATH="$ROOT_DIR${PYTHONPATH:+:$PYTHONPATH}" "$UMI_PY" -m umi.apps.check
    )
    if command -v c++ >/dev/null 2>&1; then
        KB4_TEST=$(mktemp)
        c++ -std=c++14 -DNDEBUG -I setup/trajectory/orbslam3 tests/cpp/test_kb4_bearing.cpp -o "$KB4_TEST"
        "$KB4_TEST"
        rm -f "$KB4_TEST"
    else
        echo "[-] 未安装 c++，跳过 KB4 射线几何测试"
    fi
    echo "✓ CLI 自检通过"
fi

echo ""
echo "=================================================="
echo "               已执行的测试与检查通过！"
echo "=================================================="
