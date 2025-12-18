# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 把上层目录加入头文件搜索路径，使 "addcdiv/op_kernel/..." 可以被找到
message(STATUS "Adding parent directory to include paths: ${CMAKE_CURRENT_SOURCE_DIR}/..")
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/..)

add_all_modules_sources(OPTYPE addcdiv ACLNNTYPE aclnn)