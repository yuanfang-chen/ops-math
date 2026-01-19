cmake_minimum_required(VERSION 3.14)
project(LpLoss_UT)

# 1. 设置 CANN 真实路径
set(ASCEND_REAL_HOME "/usr/local/Ascend/cann-8.5.0-beta.1")

# ==============================================================================
# [自动修复补丁]
# 读取系统头文件 -> 替换掉 CPU 不支持的 constexpr -> 保存到 build 目录
# ==============================================================================
set(SYS_MACROS_H "${ASCEND_REAL_HOME}/aarch64-linux/asc/impl/basic_api/kernel_macros.h")
set(PATCH_DIR    "${CMAKE_CURRENT_BINARY_DIR}/patched_inc")
set(PATCH_FILE   "${PATCH_DIR}/kernel_macros.h")

if(EXISTS "${SYS_MACROS_H}")
    message(STATUS "Found system kernel_macros.h, applying patch...")
    file(READ "${SYS_MACROS_H}" FILE_CONTENT)
    
    # 核心替换逻辑：把 constexpr(...) 替换为整数常量
    string(REPLACE "constexpr(g_coreType == AscendC::AIC)" "0" FILE_CONTENT "${FILE_CONTENT}")
    string(REPLACE "constexpr(g_coreType == AscendC::AIV)" "1" FILE_CONTENT "${FILE_CONTENT}")
    string(REPLACE "constexpr(g_coreType != AscendC::AIC)" "1" FILE_CONTENT "${FILE_CONTENT}")
    string(REPLACE "constexpr(g_coreType != AscendC::AIV)" "0" FILE_CONTENT "${FILE_CONTENT}")
    
    # 创建目录并写入修复后的文件
    file(MAKE_DIRECTORY ${PATCH_DIR})
    file(WRITE "${PATCH_FILE}" "${FILE_CONTENT}")
else()
    message(FATAL_ERROR "Cannot find ${SYS_MACROS_H}, check ASCEND_REAL_HOME path!")
endif()

# ==============================================================================
# 编译配置
# ==============================================================================
add_compile_options(
    -std=c++17 -g -O0
    -Wno-builtin-macro-redefined 
    -Wno-macro-redefined
    -Wno-deprecated-declarations
    -D__CCE_KT_TEST__
    -D__ASCEND_C__
    -D__DAV_C220__
)

# GTest
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://gitee.com/mirrors/googletest.git
  GIT_TAG        v1.14.0
)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Include 路径
include_directories(
    # 1. [最高优先级] 我们刚刚修补好的头文件目录
    ${PATCH_DIR}

    # 2. CPU 仿真库
    ${ASCEND_REAL_HOME}/tools/tikicpulib/lib/include
    
    # 3. 系统头文件
    ${ASCEND_REAL_HOME}/aarch64-linux/asc/include/interface
    ${ASCEND_REAL_HOME}/aarch64-linux/asc/include/basic_api
    ${ASCEND_REAL_HOME}/aarch64-linux/asc/include/impl
    ${ASCEND_REAL_HOME}/aarch64-linux/asc/impl/basic_api
    ${ASCEND_REAL_HOME}/aarch64-linux/asc/include
    ${ASCEND_REAL_HOME}/aarch64-linux/asc
    ${ASCEND_REAL_HOME}/aarch64-linux/include
    
    ../../../../op_kernel
)

# 库文件查找
set(CANN_LIB_PATH ${ASCEND_REAL_HOME}/tools/tikicpulib/lib)
find_library(lib_stubreg   libtikicpulib_stubreg.so   PATHS ${CANN_LIB_PATH} NO_DEFAULT_PATH)
find_library(lib_cceprint  libtikicpulib_cceprint.so  PATHS ${CANN_LIB_PATH} NO_DEFAULT_PATH)
find_library(lib_npuchk    libtikicpulib_npuchk.so    PATHS ${CANN_LIB_PATH} NO_DEFAULT_PATH)

add_executable(lp_loss_ut test_lp_loss.cpp)

target_link_libraries(lp_loss_ut
    PRIVATE
    GTest::gtest_main
    ${lib_stubreg}
    ${lib_cceprint}
    ${lib_npuchk}
)