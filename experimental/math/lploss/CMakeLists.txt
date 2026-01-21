# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.14)
project(LpLoss)

# 顶层 ops-math 根目录，用于复用全局 cmake 脚本
get_filename_component(OPS_MATH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

# 1. 设置环境变量
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ENV{ASCEND_HOME_PATH} "/usr/local/Ascend/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})

# 2. 设置模块路径
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")

# 3. 加载构建脚本 (顺序必须正确)
if(EXISTS "${OPS_MATH_ROOT}/cmake/config.cmake")
    include(${OPS_MATH_ROOT}/cmake/config.cmake)
else()
    message(WARNING "${OPS_MATH_ROOT}/cmake/config.cmake not found, fallback to local defaults")
    if(NOT DEFINED vendor_name)
        set(vendor_name "custom")
    endif()
    if(NOT DEFINED ASCEND_COMPUTE_UNIT)
        set(ASCEND_COMPUTE_UNIT ascend910b)
    endif()
endif()

# 顶层工程已定义 intf_pub 时无需重复定义，避免目标名冲突
if(NOT TARGET intf_pub)
    if(EXISTS "${OPS_MATH_ROOT}/cmake/intf.cmake")
        include(${OPS_MATH_ROOT}/cmake/intf.cmake)
    elseif(EXISTS "${OPS_MATH_ROOT}/cmake/intf_pub_linux.cmake")
        include(${OPS_MATH_ROOT}/cmake/intf_pub_linux.cmake)
    endif()
endif()

if(EXISTS "${OPS_MATH_ROOT}/cmake/func.cmake")
    include(${OPS_MATH_ROOT}/cmake/func.cmake)
else()
    message(WARNING "${OPS_MATH_ROOT}/cmake/func.cmake not found, define minimal stubs")
endif()

# 提供缺省的构建函数以便最小化编译流程
if(NOT COMMAND add_ops_compile_options)
    function(add_ops_compile_options)
        # no-op fallback
    endfunction()
endif()

if(NOT COMMAND add_kernels_compile)
    function(add_kernels_compile)
        # 标记已编译算子，避免上层空列表报错
        set(COMPILED_OPS "${COMPILED_OPS};lploss" PARENT_SCOPE)
        set(COMPILED_OPS "${COMPILED_OPS};lploss" CACHE STRING "compiled ops" FORCE)
        add_custom_target(lp_loss_kernel_stub)
    endfunction()
endif()

# 4. 添加子目录（仿照 sqrt 样例，不再额外生成 op_api 接口）
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# -----------------------------------------------------------------------------
# 5. [核心修复] 添加打包配置
#    没有这部分，make package 就会报错
# -----------------------------------------------------------------------------
if(NOT DEFINED vendor_name)
    set(vendor_name "custom")
endif()

set(CPACK_PACKAGE_NAME "custom_opp_${vendor_name}")
set(CPACK_PACKAGE_VERSION "1.0")
set(CPACK_PACKAGE_DESCRIPTION "Ascend Operator Project")
# STGZ 格式用于生成 .run 安装包
set(CPACK_GENERATOR "STGZ") 
set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}_${ASCEND_COMPUTE_UNIT}_${CPACK_PACKAGE_VERSION}")
set(CPACK_STRIP_FILES TRUE)

# 必须在最后 include CPack
include(CPack)