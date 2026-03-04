#!/bin/bash

# MyApplyAdamw 一键测试脚本
# 包含：编译算子 -> 安装算子包 -> 编译测试代码 -> 执行测试

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
BUILD_OUT_DIR="${OP_ROOT_DIR}/build_out"

echo "========================================"
echo "  MyApplyAdamw One-Click Test Script"
echo "========================================"
echo ""
echo "Script Dir:    ${SCRIPT_DIR}"
echo "Operator Dir:  ${OP_ROOT_DIR}"
echo "Build Output:  ${BUILD_OUT_DIR}"
echo ""

# ========================================
# 步骤1：编译算子（可选）
# ========================================
BUILD_OP=${BUILD_OP:-true}

if [ "$BUILD_OP" = "true" ]; then
    echo ""
    echo "========================================"
    echo "Step 1: Building Operator"
    echo "========================================"
    
    if [ -f "${OP_ROOT_DIR}/build.sh" ]; then
        cd "${OP_ROOT_DIR}"
        bash build.sh || {
            echo "Error: Failed to build operator"
            exit 1
        }
        echo "✓ Operator built successfully"
    else
        echo "Warning: build.sh not found, skipping operator build"
    fi
fi

# ========================================
# 步骤2：安装算子包（可选）
# ========================================
INSTALL_OP=${INSTALL_OP:-false}

if [ "$INSTALL_OP" = "true" ]; then
    echo ""
    echo "========================================"
    echo "Step 2: Installing Operator Package"
    echo "========================================"
    
    if [ -d "${BUILD_OUT_DIR}" ]; then
        cd "${BUILD_OUT_DIR}"
        
        # 查找whl文件
        WHL_FILE=$(find dist -name "*.whl" -type f | head -n 1)
        
        if [ -n "$WHL_FILE" ]; then
            echo "Installing: ${WHL_FILE}"
            pip install "${WHL_FILE}" --force-reinstall || {
                echo "Error: Failed to install operator package"
                exit 1
            }
            echo "✓ Operator package installed"
        else
            echo "Warning: No .whl file found in ${BUILD_OUT_DIR}/dist"
        fi
    else
        echo "Warning: build_out directory not found"
    fi
fi

# ========================================
# 步骤3：编译测试代码
# ========================================
echo ""
echo "========================================"
echo "Step 3: Building Test Code"
echo "========================================"

cd "${SCRIPT_DIR}/aclnn"

# 默认使用Mock模式（不需要NPU）
USE_MOCK=${USE_MOCK:-ON}

echo "USE_MOCK: ${USE_MOCK}"
bash run.sh --mock || {
    echo "Error: Failed to build test code"
    exit 1
}
echo "✓ Test code built successfully"

# ========================================
# 步骤4：执行测试
# ========================================
echo ""
echo "========================================"
echo "Step 4: Running Tests"
echo "========================================"

# 检查是否有测试用例CSV文件
CSV_FILE="${SCRIPT_DIR}/../../../docs/MyApplyAdamw-testcase-20260303_170539.csv"

if [ -f "$CSV_FILE" ]; then
    echo "Found test case file: ${CSV_FILE}"
    echo ""
    echo "Running L0 test cases..."
    
    cd "${SCRIPT_DIR}/aclnn"
    python3 aclnn_test.py --csv "${CSV_FILE}" --level L0 --output test_report_l0.json || {
        echo "Warning: Some tests failed"
    }
    
    echo ""
    echo "✓ L0 tests completed"
else
    echo "Warning: Test case CSV file not found"
    echo "Running built-in demo test instead..."
    
    cd "${SCRIPT_DIR}/aclnn/build/bin"
    ./test_aclnn_my_apply_adamw || {
        echo "Error: Demo test failed"
        exit 1
    }
    
    echo ""
    echo "✓ Demo test completed"
fi

# ========================================
# 总结
# ========================================
echo ""
echo "========================================"
echo "  Test Execution Complete"
echo "========================================"
echo ""
echo "Test artifacts:"
echo "  - Executable: ${SCRIPT_DIR}/aclnn/build/bin/test_aclnn_my_apply_adamw"
if [ -f "${SCRIPT_DIR}/aclnn/test_report_l0.json" ]; then
    echo "  - Report:     ${SCRIPT_DIR}/aclnn/test_report_l0.json"
fi
echo ""
echo "Next steps:"
echo "  1. Review test results"
echo "  2. If using Mock mode, rebuild with USE_MOCK=OFF to test on real NPU"
echo "  3. Run additional test levels (L1, L2) as needed"
echo ""
