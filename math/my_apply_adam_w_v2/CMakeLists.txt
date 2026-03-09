# CMakeLists.txt for my_apply_adam_w_v2 operator
# 算子名称: my_apply_adam_w_v2
# 目标架构: Ascend910B
# 开发时间: 2026-03-09

cmake_minimum_required(VERSION 3.16)

# ============================================================================
# 基础配置
# ============================================================================

# 算子名称
set(OP_TYPE "my_apply_adam_w_v2")

# 支持的芯片类型（仅支持 Ascend910B）
set(SUPPORT_COMPUTE_UNIT "ascend910b")
# 设置每种芯片类型对应的tiling文件目录（使用.表示op_host根目录）
set(SUPPORT_TILING_DIR ".")

# ============================================================================
# 源文件配置
# ============================================================================

# 添加所有模块源文件（使用 ops-math 标准接口）
add_all_modules_sources(
    OPTYPE ${OP_TYPE}
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT}
    TILING_DIR ${SUPPORT_TILING_DIR}
    DISABLE_IN_OPP TRUE
)
