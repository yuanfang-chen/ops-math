#!/bin/bash
# ApplyAdamWV2 ST 测试运行脚本
# Phase 1: L0 基础用例测试

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

echo -e "${YELLOW}========================================${NC}"
echo -e "${YELLOW}ApplyAdamWV2 ST Test - Phase 1${NC}"
echo -e "${YELLOW}========================================${NC}"
echo ""

# 检查 Python 环境
echo -e "${YELLOW}[1/4] Checking Python environment...${NC}"
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python found: $(python3 --version)${NC}"
echo ""

# 检查依赖
echo -e "${YELLOW}[2/4] Checking dependencies...${NC}"
if ! python3 -c "import torch" 2>/dev/null; then
    echo -e "${RED}Error: torch not installed${NC}"
    echo "Please run: pip install -r requirements.txt"
    exit 1
fi
if ! python3 -c "import pytest" 2>/dev/null; then
    echo -e "${RED}Error: pytest not installed${NC}"
    echo "Please run: pip install -r requirements.txt"
    exit 1
fi
echo -e "${GREEN}✓ Dependencies satisfied${NC}"
echo ""

# 生成测试用例
echo -e "${YELLOW}[3/4] Generating test cases...${NC}"
python3 testcase_generator.py
echo -e "${GREEN}✓ Test cases generated${NC}"
echo ""

# 运行测试
echo -e "${YELLOW}[4/4] Running tests...${NC}"
echo ""

# 运行 L0 测试
echo -e "${GREEN}Running L0 test cases...${NC}"
python3 -m pytest test_apply_adam_w_v2_st.py::TestApplyAdamWV2::test_l0_function \
    -v \
    -s \
    --tb=short \
    --maxfail=5 \
    2>&1 | tee test_results_l0.log

# 检查测试结果
if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}✓ All L0 tests passed!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "Test log saved to: test_results_l0.log"
    exit 0
else
    echo ""
    echo -e "${RED}========================================${NC}"
    echo -e "${RED}✗ Some tests failed${NC}"
    echo -e "${RED}========================================${NC}"
    echo ""
    echo "Please check: test_results_l0.log"
    exit 1
fi
