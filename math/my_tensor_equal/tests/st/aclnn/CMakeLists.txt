# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.5.1)
project(MyTensorEqual_ST_Test)

set(CMAKE_CXX_STANDARD 11)

find_package(ACL REQUIRED)

add_executable(test_aclnn_my_tensor_equal test_aclnn_my_tensor_equal.cpp)

target_link_libraries(test_aclnn_my_tensor_equal
    ${ACL_LIBRARIES}
    ascendcl
    acl_op_compiler
    nnopbase
)

target_include_directories(test_aclnn_my_tensor_equal PRIVATE
    ${ACL_INCLUDE_DIRS}
)
