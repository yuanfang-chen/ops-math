#!/bin/bash

# 创建测试数据
mkdir -p msprof_test_data

# 生成不同规模的测试数据
for size in 1024 4096 16384 65536 262144 1048576; do
    dd if=/dev/urandom of=msprof_test_data/input_${size}.bin bs=1 count=$size 2>/dev/null
done

echo "=== msprof性能测试 ==="
echo "测试数据已生成"

# 使用msprof运行算子（通过Python调用）
msprof --application="python3 test_sign_bits_unpack.py" \
       --output=./msprof_output \
       --task-time=on \
        --ai-core=on \
        --ascendcl=on 2>&1 | tee msprof_output/msprof_run.log

echo "=== msprof测试完成 ==="
echo "报告位置: ./msprof_output"
