#!/bin/bash
# atanh 算子 UT 测试执行脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
CLEAN_BUILD=true
VERBOSE=""

while [[ $# -gt 0 ]]; do
    case $1 in
        -c|--clean)
            if [ "$2" = "false" ]; then CLEAN_BUILD=false; shift 2
            else CLEAN_BUILD=true; shift; fi ;;
        -v|--verbose) VERBOSE="VERBOSE=1"; shift ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo "  -c, --clean      清理构建目录（默认: true）"
            echo "  -v, --verbose    显示详细输出"
            exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

echo "========================================"
echo "atanh 算子 UT 测试"
echo "========================================"

if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "警告: 未设置 ASCEND_HOME_PATH"
    export ASCEND_HOME_PATH=/home/developer/Ascend/cann
fi

export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}

if [ "$CLEAN_BUILD" = true ]; then
    rm -rf "${BUILD_DIR}"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. ${VERBOSE}
make -j$(nproc) ${VERBOSE}

cd "${BUILD_DIR}/op_host"
if [ ! -f "./atanh_op_host_ut" ]; then
    echo "错误: UT 可执行文件不存在"; exit 1
fi

./atanh_op_host_ut
TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then echo "测试结果: PASS"
else echo "测试结果: FAIL"; fi
echo "========================================"

exit $TEST_RESULT
