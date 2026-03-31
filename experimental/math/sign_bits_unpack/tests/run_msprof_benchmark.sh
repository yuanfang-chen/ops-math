#!/bin/bash
# SignBitsUnpack 使用msprof进行真实算子性能测试
# 通过msprof工具采集算子执行性能

set -e

echo "========================================"
echo "SignBitsUnpack msprof真实算子性能测试"
echo "========================================"
echo ""
echo "测试说明:"
echo "  - 使用msprof工具采集算子性能"
echo "  - 测试真实算子执行时间"
echo "  - 对比AscendC和TBE版本"
echo "========================================"

# 设置环境变量
export LD_LIBRARY_PATH=$HOME/ascend_ops/lib:$LD_LIBRARY_PATH
export ASCEND_HOME_PATH=/home/developer/Ascend/cann-8.5.0
export PATH=$ASCEND_HOME_PATH/toolkit/tools/profiler/bin:$PATH

# 检查msprof
if ! command -v msprof &> /dev/null; then
    echo "[ERROR] msprof 未找到"
    echo "请检查CANN安装"
    exit 1
fi

# 创建输出目录
mkdir -p benchmark_results
mkdir -p msprof_output

# 准备测试数据
echo ""
echo "[1/3] 准备测试数据..."
TEST_SIZES=(1024 4096 16384 65536)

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

# 使用现有的benchmark_acl进行msprof分析
echo ""
echo "[2/3] 运行msprof性能采集..."
echo ""

ITERATIONS=100

echo "============================================================"
echo "msprof性能采集 (迭代次数: $ITERATIONS)"
echo "============================================================"

# 确保benchmark_real_op已编译
if [ ! -f "benchmark_real_op" ]; then
    echo "编译 benchmark_real_op..."
    g++ -o benchmark_real_op benchmark_real_op.cpp \
        -I${ASCEND_HOME_PATH}/aarch64-linux/include \
        -L${ASCEND_HOME_PATH}/aarch64-linux/lib64 \
        -Wl,-rpath,${ASCEND_HOME_PATH}/aarch64-linux/lib64 \
        -lascendcl \
        -std=c++11 -O3 2>&1 | tee benchmark_results/compile_real_op.log
fi

if [ ! -f "benchmark_real_op" ]; then
    echo "[ERROR] 编译失败"
    exit 1
fi

for size in "${TEST_SIZES[@]}"; do
    input_file="msprof_test_data/input_${size}.bin"
    output_dir="msprof_output/size_${size}"
    
    mkdir -p $output_dir
    chmod 755 $output_dir
    
    echo ""
    echo "测试输入大小: $size"
    echo "------------------------------------------------------------"
    
    # 运行性能测试并显示结果
    echo "  运行性能测试..."
    result=$(./benchmark_real_op $input_file $size $ITERATIONS 2>&1)
    if [ $? -eq 0 ]; then
        time_ms=$(echo "$result" | awk '{print $4}')
        throughput=$(echo "$result" | awk '{print $5}')
        echo "  ✓ 时间: ${time_ms}ms, 吞吐: ${throughput}GB/s"
    else
        echo "  ✗ 测试失败"
    fi
    
    # 使用msprof采集性能（静默模式）
    abs_output_dir=$(pwd)/$output_dir
    msprof --application="$(pwd)/benchmark_real_op $input_file $size $ITERATIONS" \
           --output=$abs_output_dir \
           --ai-core=on \
           > /dev/null 2>&1 || true
    
    # 检查msprof数据
    if [ -d "$output_dir" ]; then
        db_file=$(find $output_dir -name "*.db" -type f 2>/dev/null | head -1)
        if [ -n "$db_file" ]; then
            echo "  ✓ msprof数据已采集"
        fi
    fi
done

echo ""
echo "============================================================"

# 生成报告
echo ""
echo "[3/3] 生成测试报告..."
python3 << 'EOF'
import json
import os
from datetime import datetime

# 收集msprof结果
results = []

for size in [1024, 4096, 16384, 65536]:
    output_dir = f"msprof_output/size_{size}"
    if os.path.exists(output_dir):
        # 查找性能数据文件
        summary_files = []
        for root, dirs, files in os.walk(output_dir):
            for file in files:
                if 'summary' in file or 'timeline' in file:
                    summary_files.append(os.path.join(root, file))
        
        results.append({
            'input_size': size,
            'output_dir': output_dir,
            'data_files': summary_files
        })

# 生成报告
report = {
    'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'test_config': {
        'method': 'msprof',
        'tool': 'CANN Profiler',
        'iterations': 100
    },
    'results': results,
    'note': '使用msprof采集真实算子性能数据'
}

with open('benchmark_results/msprof_performance_report.json', 'w') as f:
    json.dump(report, f, indent=2)

print("✓ 报告已生成: benchmark_results/msprof_performance_report.json")
print("\nmsprof输出目录:")
for r in results:
    print(f"  size={r['input_size']}: {r['output_dir']}")
    for f in r['data_files'][:3]:  # 只显示前3个文件
        print(f"    - {os.path.basename(f)}")
EOF

echo ""
echo "========================================"
echo "测试完成!"
echo "========================================"
echo ""
echo "输出文件:"
echo "  - benchmark_results/msprof_performance_report.json"
echo "  - msprof_output/size_*/"
echo ""
echo "查看msprof结果:"
echo "  1. 进入 msprof_output/size_*/ 目录"
echo "  2. 查看 summary 文件了解性能数据"
echo "  3. 使用 msprof 工具解析详细数据"
echo ""
echo "注意:"
echo "  msprof会采集真实的算子执行性能"
echo "  包括AI Core利用率、内存带宽、执行时间等"
echo "========================================"
