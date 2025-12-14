#!/bin/bash

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=====================================${NC}"
echo -e "${GREEN}   Im2Col Host UT Test Runner${NC}"
echo -e "${GREEN}=====================================${NC}"

# 检查环境变量
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo -e "${RED}ERROR: ASCEND_HOME_PATH is not set${NC}"
    exit 1
fi

echo -e "${YELLOW}ASCEND_HOME_PATH: $ASCEND_HOME_PATH${NC}"

# 检查 GTest 是否安装
if ! pkg-config --exists gtest; then
    echo -e "${YELLOW}WARNING: GTest not found via pkg-config${NC}"
    echo -e "${YELLOW}Trying to use system GTest...${NC}"
fi

# 创建 build 目录
echo -e "\n${YELLOW}[1/4] Creating build directory...${NC}"
rm -rf build
mkdir -p build
cd build

# 运行 cmake
echo -e "\n${YELLOW}[2/4] Running cmake...${NC}"
cmake .. || {
    echo -e "${RED}ERROR: cmake failed${NC}"
    exit 1
}

# 编译
echo -e "\n${YELLOW}[3/4] Compiling...${NC}"
make -j$(nproc) || {
    echo -e "${RED}ERROR: make failed${NC}"
    exit 1
}

# 运行测试
echo -e "\n${YELLOW}[4/4] Running tests...${NC}"
echo -e "${GREEN}=====================================${NC}"

# 设置环境变量
export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

# 运行测试（详细输出）
./bin/im2col_host_ut --gtest_color=yes || {
    echo -e "${RED}=====================================${NC}"
    echo -e "${RED}   TESTS FAILED${NC}"
    echo -e "${RED}=====================================${NC}"
    exit 1
}

echo -e "${GREEN}=====================================${NC}"
echo -e "${GREEN}   ALL TESTS PASSED${NC}"
echo -e "${GREEN}=====================================${NC}"

# 返回原目录
cd ..

exit 0