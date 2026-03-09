#!/bin/bash
# MyApplyAdamw 性能测试脚本（使用 Examples 测试程序）
# 此脚本使用 msprof 在真实 NPU 上采集性能数据

set -e

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OPS_MATH_ROOT="/mnt/workspace/gitCode/StoneChan_/ascendc-agent/examples/operator-develop-agents/ops-math"
OUTPUT_DIR="${SCRIPT_DIR}/perf_output"

echo "=========================================="
echo "  MyApplyAdamw 性能测试（Examples）"
echo "=========================================="
echo ""

# 1. 检查环境
echo -e "${YELLOW}[1/5] 检查环境...${NC}"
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
PERF_DIR="${OUTPUT_DIR}/perf_examples_${TIMESTAMP}"
mkdir -p "$PERF_DIR"
echo -e "${GREEN}✓ 输出目录: $PERF_DIR${NC}"
echo ""

# 3. 编译 examples 测试程序
echo -e "${YELLOW}[3/5] 编译 examples 测试程序...${NC}"
echo ""

cd "$OPS_MATH_ROOT"
bash build.sh --run_example my_apply_adamw eager cust --vendor_name=custom_math 2>&1 | tee "${PERF_DIR}/build_output.log" || {
    echo -e "${RED}编译失败${NC}"
    exit 1
}

echo ""
echo -e "${GREEN}✓ 编译完成${NC}"
echo ""

# 4. 设置设备ID
export ASCEND_DEVICE_ID=5
echo -e "${YELLOW}[4/5] 使用 NPU 设备: $ASCEND_DEVICE_ID${NC}"
echo ""

# 5. 运行性能测试
echo -e "${YELLOW}[5/5] 运行性能测试（使用 msprof 采集数据）...${NC}"
echo ""

TEST_BINARY="${OPS_MATH_ROOT}/build/test_aclnn_my_apply_adamw"

if [ ! -f "$TEST_BINARY" ]; then
    echo -e "${RED}错误: 测试二进制不存在: $TEST_BINARY${NC}"
    exit 1
fi

# 使用 msprof 运行测试程序
echo "运行性能测试..."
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

# 查找性能数据目录
PROF_DATA_DIR=$(find "$PERF_DIR" -maxdepth 1 -type d -name "PROF_*" | head -n 1)

if [ -z "$PROF_DATA_DIR" ]; then
    echo -e "${RED}错误: 未找到性能数据目录${NC}"
    ls -la "$PERF_DIR"
    exit 1
fi

echo -e "${GREEN}✓ 性能数据目录: $PROF_DATA_DIR${NC}"
echo ""

# 查找并复制 CSV 文件
PROFILER_OUTPUT="${PROF_DATA_DIR}/mindstudio_profiler_output"

if [ -d "$PROFILER_OUTPUT" ]; then
    # 复制关键性能文件
    for csv_file in task_time_*.csv api_statistic_*.csv; do
        if [ -f "${PROFILER_OUTPUT}/${csv_file}" ]; then
            cp "${PROFILER_OUTPUT}/${csv_file}" "${PERF_DIR}/${csv_file}"
            echo -e "${GREEN}✓ 已复制: ${csv_file}${NC}"
        fi
    done
    
    # 复制 JSON 文件
    for json_file in msprof_*.json; do
        if [ -f "${PROFILER_OUTPUT}/${json_file}" ]; then
            cp "${PROFILER_OUTPUT}/${json_file}" "${PERF_DIR}/${json_file}"
            echo -e "${GREEN}✓ 已复制: ${json_file}${NC}"
        fi
    done
else
    echo -e "${RED}警告: 未找到 profiler_output 目录${NC}"
fi

echo ""

# 生成性能报告
REPORT_FILE="${PERF_DIR}/performance_report.md"
cat > "$REPORT_FILE" << EOF
# MyApplyAdamw 性能分析报告

## 测试环境

- NPU 设备: Ascend 910B3 (Device ID: 5)
- CANN 版本: 9.0.0
- 测试时间: $(date '+%Y-%m-%d %H:%M:%S')
- 测试方法: Examples 测试程序 + msprof 性能采集

## 性能数据摘要

### 测试输出

\`\`\`
$(tail -50 "${PERF_DIR}/test_output.log")
\`\`\`

EOF

# 添加任务时间数据
if ls "${PERF_DIR}/task_time_"*.csv 2>/dev/null | head -n 1 >/dev/null; then
    TASK_TIME_FILE=$(ls "${PERF_DIR}/task_time_"*.csv 2>/dev/null | head -n 1)
    if [ -n "$TASK_TIME_FILE" ]; then
        echo "### 任务时间统计" >> "$REPORT_FILE"
        echo "" >> "$REPORT_FILE"
        echo '```csv' >> "$REPORT_FILE"
        cat "$TASK_TIME_FILE" >> "$REPORT_FILE"
        echo '```' >> "$REPORT_FILE"
        echo "" >> "$REPORT_FILE"
    fi
fi

# 添加 API 统计数据
if ls "${PERF_DIR}/api_statistic_"*.csv 2>/dev/null | head -n 1 >/dev/null; then
    API_STAT_FILE=$(ls "${PERF_DIR}/api_statistic_"*.csv 2>/dev/null | head -n 1)
    if [ -n "$API_STAT_FILE" ]; then
        echo "### API 统计数据" >> "$REPORT_FILE"
        echo "" >> "$REPORT_FILE"
        echo '```csv' >> "$REPORT_FILE"
        cat "$API_STAT_FILE" >> "$REPORT_FILE"
        echo '```' >> "$REPORT_FILE"
        echo "" >> "$REPORT_FILE"
    fi
fi

echo "" >> "$REPORT_FILE"
echo "---" >> "$REPORT_FILE"
echo "*报告生成时间: $(date '+%Y-%m-%d %H:%M:%S')*" >> "$REPORT_FILE"

echo -e "${GREEN}✓ 性能报告已生成: $REPORT_FILE${NC}"
echo ""

echo "=========================================="
echo "  性能测试完成"
echo "=========================================="
echo ""
echo "输出目录: $PERF_DIR"
echo "性能报告: $REPORT_FILE"
echo ""
echo "详细数据:"
echo "  - task_time_*.csv: 任务时间统计"
echo "  - api_statistic_*.csv: API 统计数据"
echo "  - msprof_*.json: 性能数据（JSON格式）"
echo ""