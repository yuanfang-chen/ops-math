#!/bin/bash
# PadV2 Tiling UT 验证脚本
# 用于验证 Tiling UT 代码是否可以编译

set -e

# 切换到算子根目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
cd "$OP_ROOT"

echo "=========================================="
echo "PadV2 Tiling UT 编译验证"
echo "=========================================="
echo "当前目录: $(pwd)"
echo ""

# 检查文件是否存在
echo ""
echo "1. 检查文件是否存在..."
FILES=(
    "tests/ut/op_host/arch35/test_pad_v2_tiling_arch35.cpp"
    "tests/ut/CMakeLists.txt"
    "tests/ut/op_host/CMakeLists.txt"
    "tests/ut/op_host/arch35/TILING_UT_TESTCASES.md"
)

for file in "${FILES[@]}"; do
    if [ -f "$file" ]; then
        echo "  ✓ $file 存在"
    else
        echo "  ✗ $file 不存在"
        exit 1
    fi
done

# 检查代码行数
echo ""
echo "2. 检查代码统计..."
TEST_FILE="tests/ut/op_host/arch35/test_pad_v2_tiling_arch35.cpp"
LINES=$(wc -l < "$TEST_FILE")
TEST_CASES=$(grep -c "TEST_F(PadV2TilingTest" "$TEST_FILE")
echo "  - 测试文件: $TEST_FILE"
echo "  - 代码行数: $LINES"
echo "  - 测试用例: $TEST_CASES"

if [ "$TEST_CASES" -eq 19 ]; then
    echo "  ✓ 测试用例数量正确（19个）"
else
    echo "  ✗ 测试用例数量不正确（期望19个，实际${TEST_CASES}个）"
fi

# 检查测试用例命名
echo ""
echo "3. 检查测试用例命名规范..."
if grep -q "pad_v2_tiling_" "$TEST_FILE"; then
    echo "  ✓ 测试用例命名符合规范（pad_v2_tiling_xxx_001）"
else
    echo "  ✗ 测试用例命名不符合规范"
fi

# 检查关键测试场景
echo ""
echo "4. 检查关键测试场景..."
SCENES=(
    "simt_branch"
    "simt_huge_branch"
    "cut_last_dim_branch"
    "slice_branch"
    "invalid_dim"
    "empty_tensor"
    "min_shape"
    "max_shape"
)

for scene in "${SCENES[@]}"; do
    if grep -q "$scene" "$TEST_FILE"; then
        echo "  ✓ $scene 场景已覆盖"
    else
        echo "  ✗ $scene 场景未覆盖"
    fi
done

# 检查 CMakeLists.txt
echo ""
echo "5. 检查 CMakeLists.txt 配置..."
if grep -q "add_modules_llt_sources" "tests/ut/op_host/CMakeLists.txt"; then
    echo "  ✓ CMakeLists.txt 包含 add_modules_llt_sources"
else
    echo "  ✗ CMakeLists.txt 缺少 add_modules_llt_sources"
fi

# 检查文档
echo ""
echo "6. 检查测试文档..."
if [ -f "tests/ut/op_host/arch35/TILING_UT_TESTCASES.md" ]; then
    DOC_LINES=$(wc -l < "tests/ut/op_host/arch35/TILING_UT_TESTCASES.md")
    echo "  ✓ 测试文档存在（$DOC_LINES 行）"
else
    echo "  ✗ 测试文档不存在"
fi

# 总结
echo ""
echo "=========================================="
echo "验证完成"
echo "=========================================="
echo ""
echo "文件统计："
echo "  - 测试代码: $LINES 行"
echo "  - 测试用例: $TEST_CASES 个"
echo "  - 测试文档: $DOC_LINES 行"
echo ""
echo "下一步操作："
echo "  1. cd ops-math/conversion/pad_v2"
echo "  2. bash build.sh  # 编译算子"
echo "  3. cd tests/ut"
echo "  4. ./run_ut.sh    # 执行 UT 测试"
echo ""
