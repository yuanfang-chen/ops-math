# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.5.1)
project(MyTensorEqual_ST_Test)

set(CMAKE_CXX_STANDARD 11)

if(DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ASCEND_PATH $ENV{ASCEND_TOOLKIT_HOME})
else()
    set(ASCEND_PATH "/home/developer/Ascend/cann-9.0.0")
endif()

set(ACL_INCLUDE_DIRS ${ASCEND_PATH}/aarch64-linux/include)
set(ACL_LIBRARIES ${ASCEND_PATH}/aarch64-linux/lib64)
set(CUSTOM_OPP_PATH ${ASCEND_PATH}/opp/vendors/custom_math)
set(OP_BUILD_DIR "/mnt/workspace/gitCode/cann/ascendc-agent/examples/operator-develop-agents/ops-math/build")

add_executable(test_aclnn_my_tensor_equal test_aclnn_my_tensor_equal.cpp)

target_include_directories(test_aclnn_my_tensor_equal PRIVATE
    ${ACL_INCLUDE_DIRS}
    ${ACL_INCLUDE_DIRS}/aclnnop
    ${ACL_INCLUDE_DIRS}/aclnnop/level2
    ${CUSTOM_OPP_PATH}/op_api/include
    ${OP_BUILD_DIR}/autogen
)

target_link_directories(test_aclnn_my_tensor_equal PRIVATE
    ${ACL_LIBRARIES}
    ${CUSTOM_OPP_PATH}/op_api/lib
    ${OP_BUILD_DIR}
)

target_link_libraries(test_aclnn_my_tensor_equal
    ascendcl
    nnopbase
    cust_opapi
)
