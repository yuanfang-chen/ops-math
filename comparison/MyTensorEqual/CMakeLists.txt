# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

file(GLOB COMMON kernels/*.cpp kernels/*.h)

set(COMMON_SRC_LIST
    ${COMMON}
)

set(CUSTOM_SRCS
    op_host/my_tensor_equal_def.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/my_tensor_equal_tiling_arch32.cpp")
    list(APPEND CUSTOM_SRCS op_host/arch32/my_tensor_equal_tiling_arch32.cpp)
endif()

set(KERNEL_SRCS
    op_kernel/my_tensor_equal.cpp
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch32/my_tensor_equal.h")
    list(APPEND KERNEL_SRCS op_kernel/arch32/my_tensor_equal.h)
endif()

ascendc_add_custom_op(MyTensorEqual
    SRC_LIST ${KERNEL_SRCS}
    CUSTOM_SRCS ${CUSTOM_SRCS}
    DYNAMIC_SHAPE TRUE
)
