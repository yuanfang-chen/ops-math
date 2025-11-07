# Copyright (c) Huawei Technologies Co., Ltd. 2020. All rights reserved.

cmake_minimum_required(VERSION 3.5.1)
project(execute_erf_op_model)

# 编译选项
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置输出到当前构建目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# 设置ASCEND路径 - 更健壮的路径查找
if(DEFINED ENV{ASCEND_INSTALL_PATH})
    set(ASCEND_PATH $ENV{ASCEND_INSTALL_PATH})
    message(STATUS "Using ASCEND_INSTALL_PATH from environment: ${ASCEND_PATH}")
elseif(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
    message(STATUS "Using ASCEND_HOME_PATH from environment: ${ASCEND_PATH}")
elseif(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_PATH $ENV{ASCEND_TOOLKIT_HOME})
    message(STATUS "Using ASCEND_TOOLKIT_HOME from environment: ${ASCEND_PATH}")
else()
    # 尝试多个可能的安装路径
    if(EXISTS "$ENV{HOME}/Ascend/ascend-toolkit/latest")
        set(ASCEND_PATH "$ENV{HOME}/Ascend/ascend-toolkit/latest")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    elseif(EXISTS "/usr/local/Ascend/latest")
        set(ASCEND_PATH "/usr/local/Ascend/latest")
    else()
        message(WARNING "Cannot find Ascend toolkit, trying default path")
        set(ASCEND_PATH "/home/ma-user/Ascend/ascend-toolkit/latest")
    endif()
    message(STATUS "Using detected ASCEND_PATH: ${ASCEND_PATH}")
endif()

message(STATUS "Using ASCEND_PATH: ${ASCEND_PATH}")

# 检查库文件是否存在 - 更详细的搜索
set(POSSIBLE_LIB_PATHS
    "${ASCEND_PATH}/lib64"
    "${ASCEND_PATH}/lib"
    "${ASCEND_PATH}/fwkacllib/lib64"
    "${ASCEND_PATH}/acllib/lib64"
    "/usr/local/Ascend/ascend-toolkit/latest/lib64"
    "/usr/local/Ascend/latest/lib64"
)

# 查找 libacl 库文件
set(ACL_LIB "")
foreach(LIB_PATH ${POSSIBLE_LIB_PATHS})
    if(EXISTS "${LIB_PATH}/libacl.so")
        set(ACL_LIB "${LIB_PATH}/libacl.so")
        message(STATUS "Found libacl.so at: ${ACL_LIB}")
        break()
    elseif(EXISTS "${LIB_PATH}/libacl.so.1")
        set(ACL_LIB "${LIB_PATH}/libacl.so.1")
        message(STATUS "Found libacl.so.1 at: ${ACL_LIB}")
        break()
    elseif(EXISTS "${LIB_PATH}/libacl.so.1.1")
        set(ACL_LIB "${LIB_PATH}/libacl.so.1.1")
        message(STATUS "Found libacl.so.1.1 at: ${ACL_LIB}")
        break()
    endif()
endforeach()

if("${ACL_LIB}" STREQUAL "")
    # 如果没找到，列出所有可能的路径帮助调试
    message(STATUS "Searching for libacl in paths:")
    foreach(LIB_PATH ${POSSIBLE_LIB_PATHS})
        if(EXISTS "${LIB_PATH}")
            file(GLOB LIB_FILES "${LIB_PATH}/libacl.so*")
            if(LIB_FILES)
                message(STATUS "  ${LIB_PATH}: Found - ${LIB_FILES}")
            else()
                message(STATUS "  ${LIB_PATH}: No libacl files found")
            endif()
        else()
            message(STATUS "  ${LIB_PATH}: Path does not exist")
        endif()
    endforeach()
    message(FATAL_ERROR "Cannot find libacl library in any searched paths")
endif()

message(STATUS "Using ACL library: ${ACL_LIB}")

# 包含目录
include_directories(
    ${ASCEND_PATH}/include
    ${ASCEND_PATH}/acllib/include
    ${ASCEND_PATH}/fwkacllib/include
)

# 链接目录
link_directories(${ASCEND_PATH}/lib64 ${ASCEND_PATH}/lib)

# 添加可执行文件
add_executable(execute_erf_op_model execute_erf_op_model.cpp)

# 链接库
target_link_libraries(execute_erf_op_model
    ${ACL_LIB}
    stdc++
    pthread
    dl)