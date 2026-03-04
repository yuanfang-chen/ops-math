#!/bin/bash

# MyApplyAdamw ST测试编译和运行脚本
# 用法：
#   ./run.sh              # 使用Mock模式编译并运行demo测试
#   ./run.sh --real       # 使用真实NPU模式编译并运行
#   ./run.sh --test csv   # 运行CSV中的所有测试用例

set -e

# ========================================
# 环境设置
# ========================================
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

echo "ASCEND_PATH: ${_ASCEND_INSTALL_PATH}"
source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash

# ========================================
# 解析参数
# ========================================
USE_MOCK=ON
TEST_MODE="demo"
CSV_PATH=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --real)
            USE_MOCK=OFF
            shift
            ;;
        --mock)
            USE_MOCK=ON
            shift
            ;;
        --test)
            TEST_MODE="csv"
            shift
            ;;
        --csv)
            CSV_PATH="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo "Options:"
            echo "  --mock       Use mock mode (default)"
            echo "  --real       Use real NPU mode"
            echo "  --test       Run CSV test cases"
            echo "  --csv <path> Specify CSV file path"
            echo "  --help       Show this help"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# ========================================
# 编译
# ========================================
echo ""
echo "========================================"
echo "  Building MyApplyAdamw ST Test"
echo "========================================"
echo "Mode: $([ "$USE_MOCK" = "ON" ] && echo "MOCK" || echo "REAL NPU")"
echo ""

rm -rf build
mkdir -p build
cd build

cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE -DUSE_MOCK=${USE_MOCK}
make

# ========================================
# 运行测试
# ========================================
echo ""
echo "========================================"
echo "  Running Tests"
echo "========================================"
echo ""

cd bin

if [ "$TEST_MODE" = "csv" ] && [ -n "$CSV_PATH" ]; then
    echo "Running all L0 test cases from: $CSV_PATH"
    ./test_aclnn_my_apply_adamw --csv "$CSV_PATH" --all
else
    echo "Running built-in demo test"
    ./test_aclnn_my_apply_adamw
fi

echo ""
echo "========================================"
echo "  Test Execution Complete"
echo "========================================"
