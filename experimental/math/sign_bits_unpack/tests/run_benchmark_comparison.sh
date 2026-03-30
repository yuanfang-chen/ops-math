#!/bin/bash
# AscendC vs TBE 性能对比测试脚本

set -e

echo "========================================"
echo "SignBitsUnpack 性能对比测试"
echo "AscendC vs TBE"
echo "========================================"

# 设置环境变量
export LD_LIBRARY_PATH=$HOME/ascend_ops/lib:$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=/home/developer/Ascend/ascend-toolkit/latest

# 检查 benchmark 是否已编译
if [ ! -f "./benchmark_acl" ]; then
    echo ""
    echo "[1/4] 编译 benchmark..."
    g++ -o benchmark_acl benchmark_acl.cpp \
        -I${ASCEND_HOME_PATH}/include \
        -I/home/developer/ascend_ops/vendors/custom_math/op_api/include \
        -I/home/developer/Ascend/cann-8.5.0/aarch64-linux/include \
        -L/home/developer/ascend_ops/lib \
        -L/home/developer/Ascend/cann-8.5.0/aarch64-linux/lib64 \
        -L/home/developer/Ascend/cann-8.5.0/aarch64-linux/devlib/linux/aarch64 \
        -lascendcl -lacl_op_executor \
        -std=c++11 -O3
    echo "✓ 编译成功"
else
    echo ""
    echo "[1/4] benchmark 已存在，跳过编译"
fi

# 准备测试数据
echo ""
echo "[2/4] 准备测试数据..."
TEST_SIZES=(1024 4096 16384 65536 262144 1048576)

for size in "${TEST_SIZES[@]}"; do
    if [ ! -f "msprof_test_data/input_${size}.bin" ]; then
        python3 -c "
import numpy as np
import os
os.makedirs('msprof_test_data', exist_ok=True)
data = np.random.randint(0, 256, size=${size}, dtype=np.uint8)
data.tofile('msprof_test_data/input_${size}.bin')
print(f'Created input_${size}.bin')
"
    fi
done
echo "✓ 测试数据准备完成"

# 运行性能测试
echo ""
echo "[3/4] 运行性能测试..."
echo ""
echo "输入大小    输出大小    迭代次数    时间(ms)    吞吐(GB/s)"
echo "--------------------------------------------------------"

for size in "${TEST_SIZES[@]}"; do
    ./benchmark_acl msprof_test_data/input_${size}.bin ${size} 100
done

# msprof 性能分析（可选）
echo ""
echo "[4/4] msprof 性能分析..."
if command -v msprof &> /dev/null; then
    mkdir -p msprof_output
    msprof --application="./benchmark_acl msprof_test_data/input_4096.bin 4096 100" \
           --output=msprof_output \
           --aic-metrics=PipeUtilization \
           --sys-hardware-mem=on
    echo "✓ msprof 分析完成，结果保存在 msprof_output/"
else
    echo "⚠ msprof 未找到，跳过性能分析"
fi

echo ""
echo "========================================"
echo "测试完成！"
echo "========================================"
