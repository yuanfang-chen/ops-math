#!/bin/bash

# ReduceSumWithoutNone ST 测试运行脚本

# 设置 CANN 路径
if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

# 设置环境变量
source ${_ASCEND_INSTALL_PATH}/bin/setenv.bash

# 清理旧构建
rm -rf build
mkdir -p build
cd build

# 编译（默认使用 Mock 模式）
echo "========================================"
echo "编译 ST 测试（Mock 模式）"
echo "========================================"
cmake ../ -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE -DUSE_MOCK=ON
make

if [ $? -ne 0 ]; then
    echo "编译失败！"
    exit 1
fi

echo ""
echo "========================================"
echo "运行 ST 测试（Mock 模式 - CPU golden 验证）"
echo "========================================"
cd bin
./test_aclnn_reduce_sum_without_none

if [ $? -eq 0 ]; then
    echo ""
    echo "========================================"
    echo "测试通过！"
    echo "========================================"
else
    echo ""
    echo "========================================"
    echo "测试失败！"
    echo "========================================"
    exit 1
fi
