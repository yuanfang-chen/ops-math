# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.14)
project(LpLoss)

# ==============================================================================
# 1. 关键修复：手动定义 add_graph_plugin_sources 宏
#    (解决 op_graph/CMakeLists.txt 报错 Unknown CMake command)
# ==============================================================================
macro(add_graph_plugin_sources)
    message(STATUS "[Fallback] Compiling Graph Plugin sources...")
    file(GLOB_RECURSE SRCS *.cc *.cpp)
    # 生成动态库
    add_library(${PROJECT_NAME}_graph SHARED ${SRCS})
    
    # 尝试链接基础库 (如果环境变量存在)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        link_directories($ENV{ASCEND_HOME_PATH}/lib64)
    endif()
endmacro()

# ==============================================================================
# 2. 关键修复：手动定义 add_modules_sources 宏
#    (解决 op_host/CMakeLists.txt 报错)
# ==============================================================================
macro(add_modules_sources)
    set(options)
    set(oneValueArgs OPTYPE ACLNNTYPE)
    set(multiValueArgs)
    cmake_parse_arguments(MY "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    
    message(STATUS "[Fallback] Compiling Host sources for Op: ${MY_OPTYPE}...")
    file(GLOB SRCS *.cc *.cpp)
    add_library(${MY_OPTYPE}_host SHARED ${SRCS})
    
    # 设置 Host 侧头文件搜索路径
    target_include_directories(${MY_OPTYPE}_host PRIVATE
        $ENV{ASCEND_HOME_PATH}/include
        $ENV{ASCEND_HOME_PATH}/include/aclnn
        ${CMAKE_SOURCE_DIR}/op_kernel
    )
    
    if(DEFINED ENV{ASCEND_HOME_PATH})
        link_directories($ENV{ASCEND_HOME_PATH}/lib64)
    endif()
endmacro()

# ==============================================================================
# 3. 全局环境与路径配置
# ==============================================================================
# 自动设置 CANN 路径，优先使用环境变量
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ENV{ASCEND_HOME_PATH} "/usr/local/Ascend/latest")
endif()
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
message(STATUS "Using CANN Path: ${ASCEND_CANN_PACKAGE_PATH}")

# 全局添加头文件 (解决 #include 报错)
include_directories(
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/include/aclnn
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
)

# 基础编译选项
add_compile_options(-std=c++17 -fPIC -fstack-protector-all -g -Wl,-z,relro,-z,now,-z,noexecstack)
# 忽略未定义符号错误 (防止链接阶段报错)
add_link_options("-Wl,--unresolved-symbols=ignore-in-shared-libs")

# ==============================================================================
# 4. 自动添加子目录
# ==============================================================================
file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()

foreach(SUB_DIR ${CURRENT_DIRS})
    # 遍历所有包含 CMakeLists.txt 的子文件夹（排除 build 目录）
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt" AND NOT "${SUB_DIR}" STREQUAL "build")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()