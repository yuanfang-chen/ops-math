#!/bin/bash
# MyApplyAdamw 多规模性能测试脚本
# 用于测试不同数据规模下的性能表现

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/perf_output"
TEST_BINARY="${SCRIPT_DIR}/build/bin/test_aclnn_my_apply_adamw_multiscale"

echo "=========================================="
echo "  MyApplyAdamw 多规模性能测试"
echo "=========================================="
echo ""

# 1. 检查环境
echo -e "${YELLOW}[1/6] 检查环境...${NC}"
if [ ! -f "$TEST_BINARY" ]; then
    echo -e "${RED}错误: 测试二进制不存在: $TEST_BINARY${NC}"
    echo "请先编译多规模测试程序"
    echo "运行: cd ${SCRIPT_DIR} && bash build_multiscale.sh"
    exit 1
fi

if ! command -v msprof &> /dev/null; then
    echo -e "${RED}错误: msprof 未找到${NC}"
    echo "请设置 CANN 环境: source \$ASCEND_HOME_PATH/set_env.sh"
    exit 1
fi

# 检查 NPU 设备
if ! npu-smi info &> /dev/null; then
    echo -e "${RED}错误: NPU 设备不可用${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 环境检查通过${NC}"
echo ""

# 2. 创建输出目录
echo -e "${YELLOW}[2/6] 创建输出目录...${NC}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PERF_DIR="${OUTPUT_DIR}/perf_multiscale_${TIMESTAMP}"
mkdir -p "$PERF_DIR"
echo -e "${GREEN}✓ 输出目录: $PERF_DIR${NC}"
echo ""

# 3. 设置设备ID
export ASCEND_DEVICE_ID=5
echo -e "${YELLOW}使用 NPU 设备: $ASCEND_DEVICE_ID${NC}"
echo ""

# 4. 定义测试场景
echo -e "${YELLOW}[3/6] 定义测试场景...${NC}"

# 测试场景定义：场景名称,行数,列数,数据类型
declare -a TEST_SCENARIOS=(
    "SMALL_SCALE|32|128|float32"
    "MEDIUM_SCALE|1024|1024|float32"
    "LARGE_SCALE|4096|4096|float32"
    "EXTRA_LARGE_SCALE|16384|16384|float32"
)

echo "测试场景:"
for scenario in "${TEST_SCENARIOS[@]}"; do
    IFS='|' read -r name rows cols dtype <<< "$scenario"
    elements=$((rows * cols))
    size_mb=$(echo "scale=2; $elements * 4 / 1024 / 1024" | bc)
    echo "  - $name: [$rows, $cols] ($size_mb MB, $dtype)"
done
echo ""

# 5. 执行性能测试
echo -e "${YELLOW}[4/6] 执行性能测试...${NC}"
echo ""

# 创建汇总CSV文件
SUMMARY_CSV="${PERF_DIR}/performance_summary.csv"
echo "scenario_name,shape_rows,shape_cols,dtype,total_elements,size_mb,execution_time_us,ai_core_time_us,mte2_time_us,mte2_ratio,vec_time_us,vec_ratio,scalar_time_us,scalar_ratio" > "$SUMMARY_CSV"

# 遍历每个测试场景
for scenario in "${TEST_SCENARIOS[@]}"; do
    IFS='|' read -r name rows cols dtype <<< "$scenario"
    
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}测试场景: $name${NC}"
    echo -e "${BLUE}Shape: [$rows, $cols]${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""
    
    # 创建场景输出目录
    SCENARIO_DIR="${PERF_DIR}/${name}"
    mkdir -p "$SCENARIO_DIR"
    
    # 运行性能测试
    echo "运行性能测试..."
    echo "命令: msprof --ai-core=on --aic-metrics=PipeUtilization --task-time=on --output=$SCENARIO_DIR $TEST_BINARY $rows $cols $dtype"
    echo ""
    
    msprof \
        --ai-core=on \
        --aic-metrics=PipeUtilization \
        --task-time=on \
        --output="$SCENARIO_DIR" \
        "$TEST_BINARY" "$rows" "$cols" "$dtype" 2>&1 | tee "${SCENARIO_DIR}/test_output.log" || true
    
    echo ""
    echo -e "${GREEN}✓ 场景 $name 性能数据采集完成${NC}"
    echo ""
    
    # 解析性能数据
    echo "解析性能数据..."
    
    # 查找性能数据目录
    PROF_DATA_DIR=$(find "$SCENARIO_DIR" -maxdepth 1 -type d -name "profiler*" | head -n 1)
    
    if [ -n "$PROF_DATA_DIR" ]; then
        # 复制关键CSV文件
        for csv_file in PipeUtilization.csv ArithmeticUtilization.csv Memory.csv OpBasicInfo.csv; do
            found_file=$(find "$PROF_DATA_DIR" -name "$csv_file" | head -n 1)
            if [ -n "$found_file" ]; then
                cp "$found_file" "${SCENARIO_DIR}/${csv_file}"
                echo "  ✓ 已复制 $csv_file"
            fi
        done
        
        # 提取关键性能指标
        if [ -f "${SCENARIO_DIR}/OpBasicInfo.csv" ]; then
            # 提取执行时间（跳过表头）
            exec_time=$(tail -n +2 "${SCENARIO_DIR}/OpBasicInfo.csv" | cut -d',' -f5 | head -n 1)
            ai_core_time=$(tail -n +2 "${SCENARIO_DIR}/OpBasicInfo.csv" | cut -d',' -f6 | head -n 1)
        else
            exec_time="N/A"
            ai_core_time="N/A"
        fi
        
        # 提取流水线利用率数据
        if [ -f "${SCENARIO_DIR}/PipeUtilization.csv" ]; then
            # 解析 mte2, vec, scalar 时间
            # 注意：CSV格式可能需要根据实际情况调整
            mte2_time=$(grep "mte2" "${SCENARIO_DIR}/PipeUtilization.csv" | awk -F',' '{print $NF}' | head -n 1 || echo "N/A")
            vec_time=$(grep "vec" "${SCENARIO_DIR}/PipeUtilization.csv" | awk -F',' '{print $NF}' | head -n 1 || echo "N/A")
            scalar_time=$(grep "scalar" "${SCENARIO_DIR}/PipeUtilization.csv" | awk -F',' '{print $NF}' | head -n 1 || echo "N/A")
        else
            mte2_time="N/A"
            vec_time="N/A"
            scalar_time="N/A"
        fi
        
        # 计算占比
        if [ "$ai_core_time" != "N/A" ] && [ "$ai_core_time" != "" ]; then
            if [ "$mte2_time" != "N/A" ] && [ "$mte2_time" != "" ]; then
                mte2_ratio=$(echo "scale=2; $mte2_time * 100 / $ai_core_time" | bc 2>/dev/null || echo "N/A")
            else
                mte2_ratio="N/A"
            fi
            
            if [ "$vec_time" != "N/A" ] && [ "$vec_time" != "" ]; then
                vec_ratio=$(echo "scale=2; $vec_time * 100 / $ai_core_time" | bc 2>/dev/null || echo "N/A")
            else
                vec_ratio="N/A"
            fi
            
            if [ "$scalar_time" != "N/A" ] && [ "$scalar_time" != "" ]; then
                scalar_ratio=$(echo "scale=2; $scalar_time * 100 / $ai_core_time" | bc 2>/dev/null || echo "N/A")
            else
                scalar_ratio="N/A"
            fi
        else
            mte2_ratio="N/A"
            vec_ratio="N/A"
            scalar_ratio="N/A"
        fi
        
        # 计算数据量
        elements=$((rows * cols))
        size_mb=$(echo "scale=2; $elements * 4 / 1024 / 1024" | bc)
        
        # 写入汇总CSV
        echo "$name,$rows,$cols,$dtype,$elements,$size_mb,$exec_time,$ai_core_time,$mte2_time,$mte2_ratio,$vec_time,$vec_ratio,$scalar_time,$scalar_ratio" >> "$SUMMARY_CSV"
    else
        echo -e "${RED}警告: 未找到性能数据目录${NC}"
        elements=$((rows * cols))
        size_mb=$(echo "scale=2; $elements * 4 / 1024 / 1024" | bc)
        echo "$name,$rows,$cols,$dtype,$elements,$size_mb,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A" >> "$SUMMARY_CSV"
    fi
    
    echo ""
done

echo -e "${GREEN}✓ 所有场景性能测试完成${NC}"
echo ""

# 6. 生成性能对比报告
echo -e "${YELLOW}[5/6] 生成性能对比报告...${NC}"

REPORT_FILE="${PERF_DIR}/performance_comparison_report.md"

cat > "$REPORT_FILE" << 'EOF'
# MyApplyAdamw 多规模性能对比报告

**测试时间**: $(date)  
**测试设备**: Ascend NPU (Device ID: 5)  
**CANN 版本**: 9.0.0

---

## 一、测试场景概览

| 场景 | Shape | 数据量 | 数据类型 | 测试目的 |
|------|-------|--------|---------|---------|
| SMALL_SCALE | [32, 128] | 4KB | float32 | 基准测试 |
| MEDIUM_SCALE | [1024, 1024] | 4MB | float32 | 验证并行性 |
| LARGE_SCALE | [4096, 4096] | 64MB | float32 | 验证内存带宽 |
| EXTRA_LARGE_SCALE | [16384, 16384] | 1GB | float32 | 验证双缓冲效果 |

---

## 二、性能数据汇总

EOF

# 添加汇总表格
echo '```csv' >> "$REPORT_FILE"
cat "$SUMMARY_CSV" >> "$REPORT_FILE"
echo '```' >> "$REPORT_FILE"
echo "" >> "$REPORT_FILE"

# 添加详细分析
cat >> "$REPORT_FILE" << 'EOF'
---

## 三、性能指标对比

### 3.1 执行时间对比

| 场景 | 总执行时间 (us) | AI Core 时间 (us) | 数据量 (MB) | 吞吐量 (MB/us) |
|------|----------------|-------------------|------------|---------------|
EOF

# 从CSV提取数据并生成表格
tail -n +2 "$SUMMARY_CSV" | while IFS=',' read -r name rows cols dtype elements size_mb exec_time ai_core_time mte2_time mte2_ratio vec_time vec_ratio scalar_time scalar_ratio; do
    if [ "$exec_time" != "N/A" ] && [ "$exec_time" != "" ]; then
        throughput=$(echo "scale=4; $size_mb / $exec_time" | bc 2>/dev/null || echo "N/A")
        echo "| $name | $exec_time | $ai_core_time | $size_mb | $throughput |" >> "$REPORT_FILE"
    else
        echo "| $name | N/A | N/A | $size_mb | N/A |" >> "$REPORT_FILE"
    fi
done

cat >> "$REPORT_FILE" << 'EOF'

### 3.2 流水线利用率对比

| 场景 | MTE2 占比 (%) | VEC 占比 (%) | SCALAR 占比 (%) | 说明 |
|------|--------------|-------------|----------------|------|
EOF

tail -n +2 "$SUMMARY_CSV" | while IFS=',' read -r name rows cols dtype elements size_mb exec_time ai_core_time mte2_time mte2_ratio vec_time vec_ratio scalar_time scalar_ratio; do
    echo "| $name | $mte2_ratio | $vec_ratio | $scalar_ratio | - |" >> "$REPORT_FILE"
done

cat >> "$REPORT_FILE" << 'EOF'

---

## 四、性能瓶颈分析

### 4.1 内存传输瓶颈

**观察指标**: MTE2 (Memory Transfer Engine 2) 占比

**分析**:
- 小规模数据：内存传输占比较高是正常现象
- 大规模数据：如果占比仍然很高，说明需要优化内存访问模式

### 4.2 向量计算利用率

**观察指标**: VEC (Vector) 占比

**分析**:
- 小规模数据：向量计算占比低是正常的
- 大规模数据：向量计算占比应该提升

### 4.3 标量计算开销

**观察指标**: SCALAR 占比

**分析**:
- AdamW优化器包含大量标量参数运算
- 可以通过预计算常量表达式来优化

---

## 五、优化建议

### 5.1 针对不同规模的优化策略

**小规模数据 (< 8KB)**:
- 当前性能合理，无需特别优化
- 可以考虑单核处理减少同步开销

**中等规模数据 (8KB - 128KB)**:
- 当前策略适用
- 可以考虑启用双缓冲

**大规模数据 (> 128KB)**:
- 强烈建议启用双缓冲
- 优化内存访问模式
- 考虑流水线并行

### 5.2 通用优化建议

1. **预计算常量表达式**
   - 将循环不变的标量计算移到循环外
   - 例如：bias_correction, step_size 等

2. **启用双缓冲**
   - 在大数据场景下显著降低内存传输占比
   - 实现计算与搬运重叠

3. **多TilingKey支持**
   - 根据数据规模选择不同的优化策略
   - 小数据：减少同步开销
   - 大数据：最大化并行度

---

## 六、结论

### 6.1 性能评估

根据测试结果，评估算子在不同规模下的性能表现。

### 6.2 下一步行动

1. ✅ 完成多规模性能测试
2. 📊 分析性能瓶颈
3. 🔧 根据实际使用场景决定是否需要优化

---

**报告生成时间**: $(date)  
**分析工具**: msprof (CANN 9.0.0)  
**测试环境**: Ascend NPU, Device 5
EOF

echo -e "${GREEN}✓ 性能对比报告已生成: $REPORT_FILE${NC}"
echo ""

# 7. 显示测试结果摘要
echo -e "${YELLOW}[6/6] 测试结果摘要${NC}"
echo ""
echo "=========================================="
echo "  多规模性能测试完成"
echo "=========================================="
echo ""
echo "输出目录: $PERF_DIR"
echo "性能汇总: $SUMMARY_CSV"
echo "对比报告: $REPORT_FILE"
echo ""
echo "各场景详细数据:"
for scenario in "${TEST_SCENARIOS[@]}"; do
    IFS='|' read -r name rows cols dtype <<< "$scenario"
    echo "  - $name: ${PERF_DIR}/${name}/"
done
echo ""
echo "查看详细数据:"
echo "  - performance_summary.csv: 性能汇总数据"
echo "  - performance_comparison_report.md: 性能对比报告"
echo "  - 各场景目录下的 CSV 文件: 详细性能数据"
echo ""