#!/bin/bash
# MyApplyAdamw 性能测试脚本（使用 msprof 在真实 NPU 上运行）
# 注意：此脚本需要在真实 NPU 环境下运行

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/perf_output"
TEST_BINARY="${SCRIPT_DIR}/build/bin/test_aclnn_my_apply_adamw"

echo "=========================================="
echo "  MyApplyAdamw 性能测试（真实 NPU）"
echo "=========================================="
echo ""

# 1. 检查环境
echo -e "${YELLOW}[1/5] 检查环境...${NC}"
if [ ! -f "$TEST_BINARY" ]; then
    echo -e "${RED}错误: 测试二进制不存在: $TEST_BINARY${NC}"
    echo "请先运行: bash run.sh"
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
echo -e "${YELLOW}[2/5] 创建输出目录...${NC}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PERF_DIR="${OUTPUT_DIR}/perf_${TIMESTAMP}"
mkdir -p "$PERF_DIR"
echo -e "${GREEN}✓ 输出目录: $PERF_DIR${NC}"
echo ""

# 3. 设置设备ID
export ASCEND_DEVICE_ID=5
echo -e "${YELLOW}使用 NPU 设备: $ASCEND_DEVICE_ID${NC}"
echo ""

# 4. 运行性能测试
echo -e "${YELLOW}[3/5] 运行性能测试（使用 msprof 采集数据）...${NC}"
echo ""

# 使用 msprof 直接运行测试程序
# --ai-core: 开启 AI Core 性能数据采集
# --aic-metrics: 指定采集的性能指标（PipeUtilization 为主要指标）
# --task-time: 开启任务时间统计
# --output: 输出目录

echo "运行性能测试..."
echo "命令: msprof --ai-core=on --aic-metrics=PipeUtilization --task-time=on --output=$PERF_DIR $TEST_BINARY"
echo ""

msprof \
    --ai-core=on \
    --aic-metrics=PipeUtilization \
    --task-time=on \
    --output="$PERF_DIR" \
    "$TEST_BINARY" 2>&1 | tee "${PERF_DIR}/test_output.log" || true

echo ""
echo -e "${GREEN}✓ 性能数据采集完成${NC}"
echo ""

# 5. 解析性能数据
echo -e "${YELLOW}[4/5] 解析性能数据...${NC}"

# msprof 会生成一个以时间戳命名的目录，我们需要找到它
PROF_DATA_DIR=$(find "$PERF_DIR" -maxdepth 1 -type d -name "profiler*" | head -n 1)

if [ -z "$PROF_DATA_DIR" ]; then
    echo -e "${RED}错误: 未找到性能数据目录${NC}"
    exit 1
fi

echo -e "${GREEN}✓ 性能数据目录: $PROF_DATA_DIR${NC}"

# 查找 CSV 文件
SUMMARY_FILE="${PERF_DIR}/performance_summary.csv"

# 查找 PipeUtilization.csv
PIPE_UTIL_FILE=$(find "$PROF_DATA_DIR" -name "PipeUtilization.csv" | head -n 1)
if [ -n "$PIPE_UTIL_FILE" ]; then
    echo -e "${GREEN}✓ 找到 PipeUtilization.csv${NC}"
    echo ""
    echo "=== PipeUtilization 数据 ==="
    head -20 "$PIPE_UTIL_FILE"
    echo ""
    
    # 复制到输出目录
    cp "$PIPE_UTIL_FILE" "${PERF_DIR}/PipeUtilization.csv"
fi

# 查找 ArithmeticUtilization.csv
ARITH_UTIL_FILE=$(find "$PROF_DATA_DIR" -name "ArithmeticUtilization.csv" | head -n 1)
if [ -n "$ARITH_UTIL_FILE" ]; then
    echo -e "${GREEN}✓ 找到 ArithmeticUtilization.csv${NC}"
    echo ""
    echo "=== ArithmeticUtilization 数据 ==="
    head -20 "$ARITH_UTIL_FILE"
    echo ""
    
    # 复制到输出目录
    cp "$ARITH_UTIL_FILE" "${PERF_DIR}/ArithmeticUtilization.csv"
fi

# 查找 Memory.csv
MEMORY_FILE=$(find "$PROF_DATA_DIR" -name "Memory.csv" | head -n 1)
if [ -n "$MEMORY_FILE" ]; then
    echo -e "${GREEN}✓ 找到 Memory.csv${NC}"
    echo ""
    echo "=== Memory 数据 ==="
    head -20 "$MEMORY_FILE"
    echo ""
    
    # 复制到输出目录
    cp "$MEMORY_FILE" "${PERF_DIR}/Memory.csv"
fi

# 查找 OpBasicInfo.csv
OP_INFO_FILE=$(find "$PROF_DATA_DIR" -name "OpBasicInfo.csv" | head -n 1)
if [ -n "$OP_INFO_FILE" ]; then
    echo -e "${GREEN}✓ 找到 OpBasicInfo.csv${NC}"
    echo ""
    echo "=== OpBasicInfo 数据 ==="
    head -20 "$OP_INFO_FILE"
    echo ""
    
    # 复制到输出目录
    cp "$OP_INFO_FILE" "${PERF_DIR}/OpBasicInfo.csv"
fi

echo ""

# 6. 生成性能报告
echo -e "${YELLOW}[5/5] 生成性能报告...${NC}"

REPORT_FILE="${PERF_DIR}/performance_report.md"
cat > "$REPORT_FILE" << 'EOF'
# MyApplyAdamw 性能分析报告

## 测试环境

- NPU 设备: Ascend 910B3 (Device ID: 5)
- CANN 版本: 9.0.0
- 测试时间: $(date)

## 性能数据摘要

EOF

# 添加时间戳
echo "测试时间: $(date)" >> "$REPORT_FILE"
echo "" >> "$REPORT_FILE"

# 解析关键性能指标
if [ -f "${PERF_DIR}/OpBasicInfo.csv" ]; then
    echo "### 算子执行时间" >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
    echo '```csv' >> "$REPORT_FILE"
    cat "${PERF_DIR}/OpBasicInfo.csv" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
fi

if [ -f "${PERF_DIR}/PipeUtilization.csv" ]; then
    echo "### 流水线利用率" >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
    echo '```csv' >> "$REPORT_FILE"
    cat "${PERF_DIR}/PipeUtilization.csv" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
fi

if [ -f "${PERF_DIR}/ArithmeticUtilization.csv" ]; then
    echo "### 计算单元利用率" >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
    echo '```csv' >> "$REPORT_FILE"
    cat "${PERF_DIR}/ArithmeticUtilization.csv" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
fi

if [ -f "${PERF_DIR}/Memory.csv" ]; then
    echo "### 内存访问统计" >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
    echo '```csv' >> "$REPORT_FILE"
    cat "${PERF_DIR}/Memory.csv" >> "$REPORT_FILE"
    echo '```' >> "$REPORT_FILE"
    echo "" >> "$REPORT_FILE"
fi

echo "" >> "$REPORT_FILE"
echo "---" >> "$REPORT_FILE"
echo "*报告生成时间: $(date)*" >> "$REPORT_FILE"

echo -e "${GREEN}✓ 性能报告已生成: $REPORT_FILE${NC}"
echo ""

echo "=========================================="
echo "  性能测试完成"
echo "=========================================="
echo ""
echo "输出目录: $PERF_DIR"
echo "性能报告: $REPORT_FILE"
echo ""
echo "查看详细数据:"
echo "  - PipeUtilization.csv: 流水线利用率"
echo "  - ArithmeticUtilization.csv: 计算单元利用率"
echo "  - Memory.csv: 内存访问统计"
echo "  - OpBasicInfo.csv: 算子基础信息"
echo ""