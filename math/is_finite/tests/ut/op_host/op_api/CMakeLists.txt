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

message(STATUS "=== Debug: target_sources add test_isfinite")
if(TILING_UT OR (UT_TEST_ALL AND NOT AICPU_ONLY))
    message(STATUS "=== Debug: ops_cpp_op_tiling_utest")
    # target_sources(op_api_l0_ut PRIVATE test_isfinite.cpp)
    target_sources(op_api_l2_ut PRIVATE test_is_finite.cpp)
endif()
