#!/bin/bash
# ST 测试执行脚本

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "=========================================="
echo "my_apply_adam_w_v2 ST 测试执行脚本"
echo "=========================================="
echo ""

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 检查测试数据是否存在
if [ ! -d "test_data" ]; then
    echo -e "${YELLOW}测试数据不存在，正在生成...${NC}"
    python generate_test_data.py
    echo ""
fi

# 测试模式选择
MOCK_MODE=${1:-"mock"}  # 默认 mock 模式

if [ "$MOCK_MODE" == "mock" ]; then
    echo -e "${GREEN}运行 Mock 模式测试（无需 NPU）${NC}"
    echo ""
    python test_my_apply_adam_w_v2_st.py
elif [ "$MOCK_MODE" == "npu" ]; then
    echo -e "${GREEN}运行 NPU 模式测试（需要算子代码）${NC}"
    echo ""
    # 检查是否安装了 pytest
    if ! command -v pytest &> /dev/null; then
        echo -e "${RED}错误: pytest 未安装${NC}"
        echo "请运行: pip install pytest"
        exit 1
    fi
    
    # 运行 NPU 测试
    pytest test_my_apply_adam_w_v2_st.py -v -s --device=0
else
    echo -e "${RED}错误: 未知的测试模式 '$MOCK_MODE'${NC}"
    echo "用法: $0 [mock|npu]"
    exit 1
fi

echo ""
echo -e "${GREEN}=========================================="
echo "测试执行完成"
echo "==========================================${NC}"
