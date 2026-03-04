cmake_minimum_required(VERSION 3.14)
project(MyApplyAdamwStTest)

# 设置C++编译标准
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置编译输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "./bin")

# 设置编译选项
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# ========================================
# Mock模式开关
# ========================================
option(USE_MOCK "Use mock aclnn for testing without real operator" ON)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden - full test validation without NPU")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

# ========================================
# 查找CANN路径
# ========================================
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
elseif(NOT "$ENV{ASCEND_INSTALL_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_INSTALL_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

# 获取自定义算子包路径
set(VENDORS_DIR "${ASCEND_PATH}/opp/vendors")
file(GLOB CUSTOM_DIRS "${VENDORS_DIR}/*")
foreach(CUSTOM_DIR ${CUSTOM_DIRS})
    if(IS_DIRECTORY ${CUSTOM_DIR})
        set(TARGET_SUBDIR ${CUSTOM_DIR})
    endif()
endforeach()

if(NOT DEFINED TARGET_SUBDIR)
    message(WARNING "Custom operator package not found in ${VENDORS_DIR}")
endif()

# ========================================
# 头文件路径
# ========================================
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
)

if(NOT USE_MOCK AND DEFINED TARGET_SUBDIR)
    include_directories(
        ${TARGET_SUBDIR}/op_api/include
    )
endif()

# ========================================
# 可执行文件
# ========================================
add_executable(test_aclnn_my_apply_adamw
    test_aclnn_my_apply_adamw.cpp
)

# ========================================
# 链接库
# ========================================
target_link_libraries(test_aclnn_my_apply_adamw PRIVATE
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
)

if(NOT USE_MOCK AND DEFINED TARGET_SUBDIR)
    target_link_libraries(test_aclnn_my_apply_adamw PRIVATE
        ${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so
    )
    target_link_options(test_aclnn_my_apply_adamw PRIVATE
        "-Wl,-rpath,${TARGET_SUBDIR}/op_api/lib"
    )
endif()

# ========================================
# 安装
# ========================================
install(TARGETS test_aclnn_my_apply_adamw DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})

message(STATUS "Build configuration complete")
message(STATUS "  USE_MOCK: ${USE_MOCK}")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
