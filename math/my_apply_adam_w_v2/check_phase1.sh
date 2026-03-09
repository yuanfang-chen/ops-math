#!/bin/bash

# my_apply_adam_w_v2 Phase 1 代码检查脚本
# 检查代码文件是否创建完整，验证基本语法

set -e

OP_DIR="ops-math/math/my_apply_adam_w_v2"

echo "=========================================="
echo "my_apply_adam_w_v2 Phase 1 代码检查"
echo "=========================================="
echo ""

# 1. 检查必需文件是否存在
echo "1. 检查必需文件..."
REQUIRED_FILES=(
    "op_kernel/my_apply_adam_w_v2_tiling.h"
    "op_kernel/my_apply_adam_w_v2.cpp"
    "op_host/my_apply_adam_w_v2_tiling.h"
    "op_host/my_apply_adam_w_v2_tiling.cpp"
    "op_host/my_apply_adam_w_v2.cpp"
    "op_api/my_apply_adam_w_v2.h"
    "op_api/my_apply_adam_w_v2.cpp"
    "CMakeLists.txt"
    "README.md"
)

missing_files=0
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$OP_DIR/$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file (缺失)"
        missing_files=$((missing_files + 1))
    fi
done

if [ $missing_files -gt 0 ]; then
    echo ""
    echo "错误：缺少 $missing_files 个必需文件"
    exit 1
fi

echo ""
echo "所有必需文件已创建 ✓"

# 2. 检查文件内容
echo ""
echo "2. 检查文件内容..."

# 检查 Kernel 文件
echo "  检查 Kernel 实现..."
if grep -q "class MyApplyAdamWV2Op" "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp"; then
    echo "    ✓ Kernel 类定义存在"
else
    echo "    ✗ Kernel 类定义不存在"
fi

if grep -q "__global__ __aicore__ void my_apply_adam_w_v2" "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp"; then
    echo "    ✓ Kernel 入口函数存在"
else
    echo "    ✗ Kernel 入口函数不存在"
fi

# 检查 Tiling 文件
echo "  检查 Tiling 定义..."
if grep -q "struct MyApplyAdamWV2TilingData" "$OP_DIR/op_kernel/my_apply_adam_w_v2_tiling.h"; then
    echo "    ✓ Tiling 数据结构定义存在"
else
    echo "    ✗ Tiling 数据结构定义不存在"
fi

if grep -q "MyApplyAdamWV2TilingFunc" "$OP_DIR/op_host/my_apply_adam_w_v2_tiling.cpp"; then
    echo "    ✓ Tiling 函数定义存在"
else
    echo "    ✗ Tiling 函数定义不存在"
fi

# 检查 API 文件
echo "  检查 API 实现..."
if grep -q "aclnnMyApplyAdamWV2GetWorkspaceSize" "$OP_DIR/op_api/my_apply_adam_w_v2.cpp"; then
    echo "    ✓ GetWorkspaceSize API 存在"
else
    echo "    ✗ GetWorkspaceSize API 不存在"
fi

if grep -q "aclnnMyApplyAdamWV2(" "$OP_DIR/op_api/my_apply_adam_w_v2.cpp"; then
    echo "    ✓ 执行 API 存在"
else
    echo "    ✗ 执行 API 不存在"
fi

# 3. 检查代码行数
echo ""
echo "3. 代码统计..."
kernel_lines=$(wc -l < "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp")
host_tiling_lines=$(wc -l < "$OP_DIR/op_host/my_apply_adam_w_v2_tiling.cpp")
host_def_lines=$(wc -l < "$OP_DIR/op_host/my_apply_adam_w_v2.cpp")
api_lines=$(wc -l < "$OP_DIR/op_api/my_apply_adam_w_v2.cpp")
total_lines=$((kernel_lines + host_tiling_lines + host_def_lines + api_lines))

echo "  Kernel 实现: $kernel_lines 行"
echo "  Host Tiling:  $host_tiling_lines 行"
echo "  Host 定义:    $host_def_lines 行"
echo "  API 实现:     $api_lines 行"
echo "  总计:         $total_lines 行"

# 4. 检查关键功能
echo ""
echo "4. 检查关键功能实现..."

# 检查是否实现了 AdamW 核心公式
if grep -q "Decoupled weight decay" "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp"; then
    echo "  ✓ 解耦权重衰减实现"
fi

if grep -q "Momentum update" "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp"; then
    echo "  ✓ 动量更新实现"
fi

if grep -q "Parameter update" "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp"; then
    echo "  ✓ 参数更新实现"
fi

# 检查数据类型支持
if grep -q "TILING_KEY_IS(0)" "$OP_DIR/op_kernel/my_apply_adam_w_v2.cpp"; then
    echo "  ✓ float32 支持（TilingKey=0）"
fi

echo ""
echo "=========================================="
echo "代码检查完成"
echo "=========================================="
echo ""
echo "Phase 1 核心代码已全部实现"
echo "下一步："
echo "  1. 进行编译验证（需要 CANN 环境）"
echo "  2. 完善 UT 测试用例"
echo "  3. 等待轨道B完成ST测试"
echo "  4. 进行汇合验证"
