#!/bin/bash
# atanh 算子 ST 测试执行脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
BUILD_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --help|-h)
            echo "Usage: $0 [--mock|--real]"
            echo "  --mock  Mock mode (CPU golden, no NPU)"
            echo "  --real  Real mode (NPU, default)"
            exit 0 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "atanh operator ST test"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden)"
else
    echo "Mode: Real (NPU)"
fi

# Set LD_LIBRARY_PATH for custom op
if [ -n "$ASCEND_HOME_PATH" ]; then
    VENDOR_LIB="${ASCEND_HOME_PATH}/opp/vendors/atanh_custom/op_api/lib"
    if [ -d "$VENDOR_LIB" ]; then
        export LD_LIBRARY_PATH=${VENDOR_LIB}:${LD_LIBRARY_PATH}
    fi
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi

make -j$(nproc)

echo "========================================"
echo "Running tests..."
echo "========================================"

./test_aclnn_atanh
TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then echo "Result: PASS"
else echo "Result: FAIL"; fi
echo "========================================"

exit $TEST_RESULT
