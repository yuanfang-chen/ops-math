#!/bin/bash

# LogAddExp Performance Test Script

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_perf"
ASCEND_TOOLKIT_HOME="${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.0.0}"

echo "========================================="
echo "LogAddExp Performance Test"
echo "========================================="
echo "Script Dir: ${SCRIPT_DIR}"
echo "Build Dir: ${BUILD_DIR}"
echo "ASCEND_TOOLKIT_HOME: ${ASCEND_TOOLKIT_HOME}"
echo ""

# Check environment
if [ ! -d "${ASCEND_TOOLKIT_HOME}" ]; then
    echo "Error: ASCEND_TOOLKIT_HOME not found: ${ASCEND_TOOLKIT_HOME}"
    exit 1
fi

# Create build directory
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# Compile
echo "Compiling performance test..."
g++ -std=c++17 \
    -I"${ASCEND_TOOLKIT_HOME}/include" \
    -I"/home/developer/Ascend/latest/vendors/log_add_exp_custom/op_api/include" \
    -L"${ASCEND_TOOLKIT_HOME}/lib64" \
    -L"${ASCEND_TOOLKIT_HOME}/lib64/stub" \
    -L"/home/developer/Ascend/latest/vendors/log_add_exp_custom/op_api/lib" \
    "${SCRIPT_DIR}/test_performance.cpp" \
    -o test_performance \
    -lascendcl \
    -lnnopbase \
    -lacl_op_compiler \
    -lcust_opapi \
    -Wl,-rpath="${ASCEND_TOOLKIT_HOME}/lib64" \
    -Wl,-rpath="/home/developer/Ascend/latest/vendors/log_add_exp_custom/op_api/lib"

if [ $? -ne 0 ]; then
    echo "Compilation failed!"
    exit 1
fi

echo "Compilation successful!"
echo ""

# Check NPU status
echo "Checking NPU status..."
npu-smi info -t board -i 0 | grep -E "NPU|Health|Temperature" || true
echo ""

# Run test
echo "Running performance test..."
echo "========================================="
./test_performance

exit_code=$?

echo ""
echo "========================================="
if [ ${exit_code} -eq 0 ]; then
    echo "Performance test completed successfully!"
else
    echo "Performance test failed with exit code: ${exit_code}"
fi
echo "========================================="

exit ${exit_code}
