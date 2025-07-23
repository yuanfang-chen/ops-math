# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================


message(STATUS "=== Debug: target_sources add test_isfinite")
if(TILING_UT OR (UT_TEST_ALL AND NOT AICPU_ONLY))
    message(STATUS "=== Debug: ops_cpp_op_tiling_utest")
    # target_sources(op_api_l0_ut PRIVATE test_isfinite.cpp)
    target_sources(op_api_l2_ut PRIVATE test_is_finite.cpp)
endif()
