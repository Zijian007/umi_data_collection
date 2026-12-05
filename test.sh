#!/usr/bin/env bash
# 统一测试、前端 JS 测试与 CLI/架构检查入口（具体编排见 tests/run.py）。
# 常用用法:
#   ./test.sh --help                     # 查看完整参数帮助
#   ./test.sh --all                      # 全量运行（单元 + JS + CLI 自检 + KB4 C++ + 架构检查）
#   UMI_TEST_JOBS=1 ./test.sh --unit test_devices_and_versions.InventoryTests
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEPS_DIR="${UMI_DEPS:-$ROOT_DIR/.deps}"
TEST_PY="python3"
for candidate in "$DEPS_DIR/calib_env/bin/python" "$DEPS_DIR/env/bin/python"; do
    if [ -x "$candidate" ]; then
        TEST_PY="$candidate"
        break
    fi
done

exec "$TEST_PY" "$ROOT_DIR/tests/run.py" "$@"
