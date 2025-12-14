cmake_minimum_required(VERSION 3.14)
project(IM2COL_HOST_UT)

# 设置C++标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译选项
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -O2 -Wall -Werror")

# 设置输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ASCEND_PATH
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/home/ma-user/Ascend/latest")
endif()

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

# 查找 GTest
find_package(GTest REQUIRED)
if(NOT GTest_FOUND)
    message(FATAL_ERROR "GTest not found. Please install googletest.")
endif()

# 头文件路径
include_directories(
    ${ASCEND_PATH}/include
    ${ASCEND_PATH}/include/aclnn
    ${GTEST_INCLUDE_DIRS}
)

# 库文件路径
link_directories(
    ${ASCEND_PATH}/lib64
)

# 添加可执行文件
add_executable(im2col_host_ut
    im2col_host_ut.cpp
)

# 链接库
target_link_libraries(im2col_host_ut
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${ASCEND_PATH}/lib64/libopapi.so
    ${ASCEND_PATH}/lib64/libruntime.so
    GTest::GTest
    GTest::Main
    pthread
    dl
)

# 设置 RPATH
set_target_properties(im2col_host_ut PROPERTIES
    BUILD_RPATH "${ASCEND_PATH}/lib64"
    INSTALL_RPATH "${ASCEND_PATH}/lib64"
)

# 添加测试
enable_testing()
add_test(NAME Im2ColHostTest COMMAND im2col_host_ut)

# 安装
install(TARGETS im2col_host_ut
    RUNTIME DESTINATION bin
)

message(STATUS "====================================")
message(STATUS "UT Test Configuration:")
message(STATUS "  ASCEND_PATH: ${ASCEND_PATH}")
message(STATUS "  GTest Found: ${GTest_FOUND}")
message(STATUS "  Output: ${CMAKE_RUNTIME_OUTPUT_DIRECTORY}")
message(STATUS "====================================")