cmake_minimum_required(VERSION 3.14)
project(ACLNN_REDUCESUM_WITHOUT_NONE)

# 设置C++编译标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译输出目录为当前目录下的bin文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "./bin")

# 设置调试和发布模式的编译选项
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 添加 mock 模式开关
option(USE_MOCK "Use mock aclnn for testing without real operator" ON)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden - full test validation without NPU")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

# 添加可执行文件
add_executable(test_aclnn_reduce_sum_without_none
    test_aclnn_reduce_sum_without_none.cpp
)

# ASCEND_PATH（CANN软件包目录，请根据实际路径修改）
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

# 获取自定义算子包名称，存在多个自定义算子包时，只会使用其中一个
set(VENDORS_DIR "${ASCEND_PATH}/opp/vendors")
file(GLOB CUSTOM_DIRS "${VENDORS_DIR}/*")
foreach(CUSTOM_DIR ${CUSTOM_DIRS})
    if(IS_DIRECTORY ${CUSTOM_DIR})
        set(TARGET_SUBDIR ${CUSTOM_DIR})
    endif()
endforeach()

if(NOT USE_MOCK)
    if(NOT DEFINED TARGET_SUBDIR)
        message(FATAL_ERROR "在路径${ASCEND_PATH}中未找到自定义算子包")
    endif()
endif()

# 设置头文件路径
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
)

if(NOT USE_MOCK)
    include_directories(
        ${TARGET_SUBDIR}/op_api/include
        ${ASCEND_PATH}/aarch64-linux/include/aclnnop
    )
endif()

# 链接所需的动态库
if(USE_MOCK)
    # Mock 模式：只链接 ACL 基础库
    target_link_libraries(test_aclnn_reduce_sum_without_none PRIVATE
        ${ASCEND_PATH}/lib64/libascendcl.so
    )
else()
    # 真实模式：链接完整算子库
    target_link_libraries(test_aclnn_reduce_sum_without_none PRIVATE
        ${ASCEND_PATH}/lib64/libascendcl.so
        ${ASCEND_PATH}/lib64/libnnopbase.so
        ${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so
    )
    target_link_options(test_aclnn_reduce_sum_without_none PRIVATE
        "-Wl,-rpath,${TARGET_SUBDIR}/op_api/lib"
    )
endif()

# 安装目标文件到bin目录
install(TARGETS test_aclnn_reduce_sum_without_none DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
