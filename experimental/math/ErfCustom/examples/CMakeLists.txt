# Copyright (c) Huawei Technologies Co., Ltd. 2020. All rights reserved.

cmake_minimum_required(VERSION 3.5.1)
project(execute_erf_op_model)

# 编译选项
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置输出到当前构建目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# 设置ASCEND路径 - 使用绝对路径避免conda环境干扰
if(DEFINED ENV{ASCEND_INSTALL_PATH})
    set(ASCEND_PATH $ENV{ASCEND_INSTALL_PATH})
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    # 使用绝对路径
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

message(STATUS "Using ASCEND_PATH: ${ASCEND_PATH}")

# 检查库文件是否存在
if(EXISTS "${ASCEND_PATH}/lib64/libascendcl.so")
    set(ACL_LIB "${ASCEND_PATH}/lib64/libascendcl.so")
elseif(EXISTS "${ASCEND_PATH}/lib64/libascendcl.so.1")
    set(ACL_LIB "${ASCEND_PATH}/lib64/libascendcl.so.1")
else()
    # 尝试其他可能的位置
    if(EXISTS "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so")
        set(ACL_LIB "/usr/local/Ascend/ascend-toolkit/latest/lib64/libascendcl.so")
        set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    else()
        message(FATAL_ERROR "Cannot find libascendcl library")
    endif()
endif()

message(STATUS "Using ACL library: ${ACL_LIB}")

# 包含目录
include_directories(${ASCEND_PATH}/include)

# 链接目录 - 使用绝对路径
link_directories(${ASCEND_PATH}/lib64)

# 添加可执行文件
add_executable(execute_erf_op_model execute_erf_op_model.cpp)

# 链接库 - 使用正确的昇腾ACL库名
target_link_libraries(execute_erf_op_model
    ascendcl  # ← 修改1：使用正确的库名而不是绝对路径
    stdc++
    pthread
    dl)