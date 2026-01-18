# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.14)
project(LpLoss)

# 1. 设置环境变量
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ENV{ASCEND_HOME_PATH} "/usr/local/Ascend/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})

# 2. 设置模块路径
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules")

# 3. 加载构建脚本 (顺序必须正确)
include(cmake/config.cmake)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/intf.cmake")
    include(cmake/intf.cmake)
else()
    include(cmake/intf_pub.cmake)
endif()

include(cmake/func.cmake)

# 4. 添加子目录
add_subdirectory(op_host)
add_subdirectory(op_kernel)

# -----------------------------------------------------------------------------
# 5. [核心修复] 添加打包配置
#    没有这部分，make package 就会报错
# -----------------------------------------------------------------------------
if(NOT DEFINED vendor_name)
    set(vendor_name "customize")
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