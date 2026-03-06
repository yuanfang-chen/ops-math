cmake_minimum_required(VERSION 3.16)
project(test_aclnn_padv2 CXX)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 添加 Mock 开关
option(USE_MOCK "Use mock aclnn for testing without real operator" ON)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden - full test validation without NPU")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

# 查找 CANN 环境
if(NOT USE_MOCK)
    # 真实模式需要链接 ACLNN 库
    if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
        set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})
    else()
        message(FATAL_ERROR "ASCEND_TOOLKIT_HOME environment variable not set")
    endif()

    # 添加 ACLNN 头文件路径
    include_directories(${ASCEND_TOOLKIT_HOME}/include)
    
    # 添加 ACLNN 库路径
    link_directories(${ASCEND_TOOLKIT_HOME}/lib64)
endif()

# 添加可执行文件
add_executable(test_aclnn_padv2 test_aclnn_padv2.cpp)

# 链接库
if(NOT USE_MOCK)
    # 真实模式链接 ACLNN 库
    target_link_libraries(test_aclnn_padv2
        ascendcl
        nnopbase
        opapi
    )
endif()

# 安装目标（可选）
install(TARGETS test_aclnn_padv2 DESTINATION bin)
