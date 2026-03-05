cmake_minimum_required(VERSION 3.16)
project(test_aclnn_my_apply_adamw)

set(CMAKE_CXX_STANDARD 11)

# 设置CANN路径
if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
elseif(DEFINED ENV{ASCEND_INSTALL_PATH})
    set(ASCEND_PATH $ENV{ASCEND_INSTALL_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

# 包含目录
include_directories(${ASCEND_PATH}/include)
include_directories(${ASCEND_PATH}/opp/vendors/custom_math/op_api/include)

# 链接目录
link_directories(${ASCEND_PATH}/lib64)
link_directories(${ASCEND_PATH}/opp/vendors/custom_math/op_api/lib)

# 编译选项
add_compile_options(-fPIC -Wall -O2)

# 生成可执行文件
add_executable(test_aclnn_my_apply_adamw test_aclnn_my_apply_adamw.cpp)

# 链接库
target_link_libraries(test_aclnn_my_apply_adamw
    ascendcl
    nnopbase
    cust_opapi
)
