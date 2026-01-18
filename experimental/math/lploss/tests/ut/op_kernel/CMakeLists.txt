cmake_minimum_required(VERSION 3.14)
project(LpLoss_UT)

# 1. 环境变量处理
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    set(ENV{ASCEND_HOME_PATH} "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ASCEND_HOME_PATH $ENV{ASCEND_HOME_PATH})
message(STATUS "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}")

# 2. 核心编译选项 (关键修复点！)
# -D__CCE_KT_TEST__ : 开启仿真测试模式
# -D__ASCEND_C__    : 启用 Ascend C 特性
# -D__DAV_C220__    : 指定芯片架构
# -DASCEND_IS_AIV=1 : 【强制】将核类型设为常量，解决 g_coreType 报错
# -DASCEND_IS_AIC=0 : 【强制】将核类型设为常量
# -DASCEND_IS_NOT_AIV=0
# -DASCEND_IS_NOT_AIC=1
add_compile_options(
    -std=c++17 -g -O0 -Wno-builtin-macro-redefined
    -D__CCE_KT_TEST__
    -D__ASCEND_C__
    -D__DAV_C220__
    -DASCEND_IS_AIV=1
    -DASCEND_IS_AIC=0
    -DASCEND_IS_NOT_AIV=0
    -DASCEND_IS_NOT_AIC=1
)

# 3. 下载/查找 GTest
include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.14.0.zip
)
# 防止安装 GTest 到系统目录
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# 4. 头文件包含路径
include_directories(
    ${ASCEND_HOME_PATH}/tools/tikicpulib/lib/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel
    ${ASCEND_HOME_PATH}/include
    ${gtest_SOURCE_DIR}/googletest/include
    ${ASCEND_HOME_PATH}/tools/tikcpp/tikcfw
    ${ASCEND_HOME_PATH}/tools/tikcpp/tikcfw/interface
    ${ASCEND_HOME_PATH}/tools/tikcpp/tikcfw/impl
)

# 5. 源文件配置
# 直接编译 test_lp_loss.cpp，lp_loss.cpp 通过 include 包含在 test 文件中
add_executable(lp_loss_ut test_lp_loss.cpp)

# 6. 链接库
# 注意：必须链接 tikicpulib 才能运行 CPU 仿真
target_link_libraries(lp_loss_ut
    PRIVATE
    GTest::gtest_main
    ${ASCEND_HOME_PATH}/tools/tikicpulib/lib/libtikicpulib.so
)