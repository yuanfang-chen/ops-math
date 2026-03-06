# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.

cmake_minimum_required(VERSION 3.5.1)
project(MyTensorEqual_ST_Test)

set(CMAKE_CXX_STANDARD 11)

# Enable code coverage
if(ENABLE_COVERAGE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -O0 -fprofile-arcs -ftest-coverage")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g -O0 -fprofile-arcs -ftest-coverage")
endif()

if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ACL_ROOT $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ACL_ROOT "/usr/local/Ascend/ascend-toolkit")
endif()

set(ACL_INCLUDE_DIRS ${ACL_ROOT}/include)
set(ACL_LIBRARIES ${ACL_ROOT}/lib64)

add_executable(test_aclnn_my_tensor_equal test_aclnn_my_tensor_equal.cpp)

target_link_directories(test_aclnn_my_tensor_equal PRIVATE
    ${ACL_LIBRARIES}
    $ENV{ASCEND_OPP_PATH}/vendors/custom_math/op_api/lib
)

target_link_libraries(test_aclnn_my_tensor_equal
    cust_opapi
    ascendcl
    acl_op_compiler
    nnopbase
)

target_include_directories(test_aclnn_my_tensor_equal PRIVATE
    ${ACL_INCLUDE_DIRS}
    ${ACL_ROOT}/aarch64-linux/include
    ${ACL_ROOT}/aarch64-linux/include/aclnnop
    $ENV{ASCEND_OPP_PATH}/vendors/custom_math/op_api/include
)

target_include_directories(test_aclnn_my_tensor_equal PRIVATE
    ${ACL_INCLUDE_DIRS}
)
