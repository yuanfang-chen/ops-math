#!/bin/bash
# 编译多规模性能测试程序

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_multiscale"

echo "=========================================="
echo "  编译多规模性能测试程序"
echo "=========================================="
echo ""

# 1. 检查环境
echo "[1/3] 检查编译环境..."

if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "错误: ASCEND_HOME_PATH 未设置"
    echo "请设置 CANN 环境: source \$ASCEND_HOME_PATH/set_env.sh"
    exit 1
fi

echo "✓ ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
echo ""

# 2. 创建构建目录
echo "[2/3] 创建构建目录..."
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
echo "✓ 构建目录: $BUILD_DIR"
echo ""

# 3. 编译
echo "[3/3] 编译测试程序..."

# 设置编译选项
CXX="${CXX:-g++}"
CXXFLAGS="-O3 -std=c++17 -fPIC"
INCLUDE_DIRS=(
    "${ASCEND_HOME_PATH}/include"
    "${ASCEND_HOME_PATH}/include/acl"
    "${SCRIPT_DIR}"
    "${SCRIPT_DIR}/../../../op_api"  # 添加 op_api 目录
)
LIB_DIRS=(
    "${ASCEND_HOME_PATH}/lib64"
    "${ASCEND_HOME_PATH}/opp/vendors/custom_math/op_api/lib"
)
LIBS=(
    "ascendcl"
    "nnopbase"
    "cust_opapi"
)

# 构建编译命令
CMD="$CXX $CXXFLAGS"
for dir in "${INCLUDE_DIRS[@]}"; do
    CMD="$CMD -I$dir"
done
CMD="$CMD ${SCRIPT_DIR}/test_aclnn_my_apply_adamw_multiscale.cpp"
CMD="$CMD -o ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale"
for dir in "${LIB_DIRS[@]}"; do
    CMD="$CMD -L$dir"
done
for lib in "${LIBS[@]}"; do
    CMD="$CMD -l$lib"
done
CMD="$CMD -Wl,-rpath,${ASCEND_HOME_PATH}/lib64"

echo "编译命令:"
echo "$CMD"
echo ""

# 创建输出目录
mkdir -p "${BUILD_DIR}/bin"

# 执行编译
$CMD

if [ $? -eq 0 ]; then
    echo ""
    echo "✓ 编译成功!"
    echo ""
    echo "输出文件: ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale"
    echo ""
    echo "使用方法:"
    echo "  ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale <rows> <cols> [dtype]"
    echo ""
    echo "示例:"
    echo "  # 小规模测试"
    echo "  ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale 32 128 float32"
    echo ""
    echo "  # 中等规模测试"
    echo "  ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale 1024 1024 float32"
    echo ""
    echo "  # 大规模测试"
    echo "  ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale 4096 4096 float32"
    echo ""
    echo "  # 超大规模测试"
    echo "  ${BUILD_DIR}/bin/test_aclnn_my_apply_adamw_multiscale 16384 16384 float32"
    echo ""
else
    echo ""
    echo "✗ 编译失败!"
    exit 1
fi