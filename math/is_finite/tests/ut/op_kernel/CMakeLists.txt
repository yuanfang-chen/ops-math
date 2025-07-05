# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#/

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
