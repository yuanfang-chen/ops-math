#!/bin/bash
# MyApplyAdamw 性能测试脚本
# 使用 msprof 进行性能分析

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
echo "  MyApplyAdamw 性能测试"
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

echo -e "${GREEN}✓ 环境检查通过${NC}"
echo ""

# 2. 创建输出目录
echo -e "${YELLOW}[2/5] 创建输出目录...${NC}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
PERF_DIR="${OUTPUT_DIR}/perf_${TIMESTAMP}"
mkdir -p "$PERF_DIR"
echo -e "${GREEN}✓ 输出目录: $PERF_DIR${NC}"
echo ""

# 3. 运行性能测试（多个配置）
echo -e "${YELLOW}[3/5] 运行性能测试...${NC}"
echo ""

# 测试用例选择（代表性用例）
# L0-001: FP32基础功能验证 [1024, 1024]
# L0-002: FP16基础功能验证 [1024, 1024]
# L0-003: BF16基础功能验证 [1024, 1024]
# L0-006: 4D Shape验证 [16, 64, 64, 64]
# L0-020: 5D Shape验证 [4, 16, 64, 64, 64]

TEST_CASES=(
    "OP-MyApplyAdamw-L0-001"
    "OP-MyApplyAdamw-L0-002"
    "OP-MyApplyAdamw-L0-003"
    "OP-MyApplyAdamw-L0-006"
    "OP-MyApplyAdamw-L0-020"
)

for CASE_ID in "${TEST_CASES[@]}"; do
    echo -e "${YELLOW}测试用例: $CASE_ID${NC}"
    CASE_DIR="${PERF_DIR}/${CASE_ID}"
    mkdir -p "$CASE_DIR"
    
    # 运行 msprof（性能指标）
    msprof op simulator \
        --soc-version=Ascend910B \
        --aic-metrics=PipeUtilization,ArithmeticUtilization,Memory \
        --output="${CASE_DIR}/metrics" \
        "$TEST_BINARY" "$CASE_ID" > "${CASE_DIR}/stdout.log" 2>&1 || true
    
    # 运行 msprof（TimelineDetail 用于生成流水图）
    msprof op simulator \
        --soc-version=Ascend910B \
        --aic-metrics=TimelineDetail \
        --output="${CASE_DIR}/timeline" \
        "$TEST_BINARY" "$CASE_ID" > "${CASE_DIR}/stdout_timeline.log" 2>&1 || true
    
    echo -e "${GREEN}  ✓ 完成${NC}"
    echo ""
done

# 4. 汇总结果
echo -e "${YELLOW}[4/5] 汇总性能数据...${NC}"
SUMMARY_FILE="${PERF_DIR}/performance_summary.csv"
echo "case_id,task_duration_us,vec_ratio,mte2_ratio,mte3_ratio,scalar_ratio,gm_to_ub_mb,ub_to_gm_mb" > "$SUMMARY_FILE"

for CASE_ID in "${TEST_CASES[@]}"; do
    CASE_DIR="${PERF_DIR}/${CASE_ID}"
    METRICS_DIR="${CASE_DIR}/metrics"
    
    # 解析 PipeUtilization.csv
    if [ -f "${METRICS_DIR}/PipeUtilization.csv" ]; then
        # 跳过表头，取第一行数据
        DATA=$(tail -n +2 "${METRICS_DIR}/PipeUtilization.csv" | head -n 1)
        VEC_RATIO=$(echo "$DATA" | awk -F',' '{print $3}')  # aiv_vec_ratio
        MTE2_RATIO=$(echo "$DATA" | awk -F',' '{print $5}') # aiv_mte2_ratio
        MTE3_RATIO=$(echo "$DATA" | awk -F',' '{print $6}') # aiv_mte3_ratio
        SCALAR_RATIO=$(echo "$DATA" | awk -F',' '{print $8}') # aic_scalar_ratio
    else
        VEC_RATIO="N/A"
        MTE2_RATIO="N/A"
        MTE3_RATIO="N/A"
        SCALAR_RATIO="N/A"
    fi
    
    # 解析 OpBasicInfo.csv
    if [ -f "${METRICS_DIR}/OpBasicInfo.csv" ]; then
        DATA=$(tail -n +2 "${METRICS_DIR}/OpBasicInfo.csv" | head -n 1)
        TASK_DURATION=$(echo "$DATA" | awk -F',' '{print $7}')  # task_duration (us)
    else
        TASK_DURATION="N/A"
    fi
    
    # 解析 Memory.csv
    if [ -f "${METRICS_DIR}/Memory.csv" ]; then
        DATA=$(tail -n +2 "${METRICS_DIR}/Memory.csv" | head -n 1)
        GM_TO_UB=$(echo "$DATA" | awk -F',' '{print $3}')  # gm_to_ub (MB)
        UB_TO_GM=$(echo "$DATA" | awk -F',' '{print $4}')  # ub_to_gm (MB)
    else
        GM_TO_UB="N/A"
        UB_TO_GM="N/A"
    fi
    
    echo "${CASE_ID},${TASK_DURATION},${VEC_RATIO},${MTE2_RATIO},${MTE3_RATIO},${SCALAR_RATIO},${GM_TO_UB},${UB_TO_GM}" >> "$SUMMARY_FILE"
done

echo -e "${GREEN}✓ 汇总完成: $SUMMARY_FILE${NC}"
echo ""

# 5. 显示结果摘要
echo -e "${YELLOW}[5/5] 性能数据摘要${NC}"
echo ""
cat "$SUMMARY_FILE" | column -t -s','
echo ""

echo "=========================================="
echo "  性能测试完成"
echo "=========================================="
echo ""
echo "详细结果目录: $PERF_DIR"
echo "汇总文件: $SUMMARY_FILE"
echo ""
echo "查看 Timeline:"
echo "  1. 打开 Chrome 浏览器，访问 chrome://tracing"
echo "  2. 点击 Load，加载 ${PERF_DIR}/*/timeline/trace.json"
echo ""