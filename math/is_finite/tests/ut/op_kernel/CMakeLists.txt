# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================


file(GLOB CURRENT_SOURCE_DIRS LIST_DIRECTORIES true ${CMAKE_CURRENT_SOURCE_DIR}/*)
message(STATUS "=== Debug: CURRENT_SOURCE_DIRS =${CURRENT_SOURCE_DIRS} ")
foreach(SUB_DIR ${CURRENT_SOURCE_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

set(is_finite_tiling_files
        ${CANN_ROOT}/ops/math/is_finite/op_host/is_finite_tiling.cpp
        ${CANN_ROOT}/ops/math/is_finite/op_host/is_finite_tiling_arch35.cpp
        )

AddOpTestCase(is_finite "ascend910_9599" "-DDTYPE_X=float" "${is_finite_tiling_files}")

# if(FAST_OP_UT OR (UT_TEST_ALL AND NOT AICPU_ONLY))
#     target_sources(fast_op_utest PRIVATE test_is_finite.cpp)
# endif()

if(ASCENDC_OP_UT OR (UT_TEST_ALL AND NOT AICPU_ONLY))
    # target_sources(ascendc_op_utest PRIVATE test_xxx..cpp)
endif()
