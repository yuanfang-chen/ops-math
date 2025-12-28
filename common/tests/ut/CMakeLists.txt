# Copyright 2020 Huawei Technologies Co., Ltd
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
# ============================================================================
if(AICPU_ONLY)
# testcases for aicpu
if(BUILD_OPEN_PROJECT)
    add_subdirectory(aicpu_test)
endif()

else()

# testcases for op_proto
if(UT_TEST_ALL OR PROTO_UT)
    add_subdirectory(ops_test)
endif()
# testcases for op_tiling
if(UT_TEST_ALL OR TILING_UT)
    add_subdirectory(op_tiling_test)
endif()

if(UT_TEST_ALL OR OP_API_UT)
    add_subdirectory(op_api_test)
endif()

if(UT_TEST_ALL OR FAST_OP_UT OR ASCENDC_OP_UT)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-access-control")

    set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/toolkit/tools/tikicpulib/lib/cmake)
    find_package(tikicpulib REQUIRED)
    find_program(LLVM-LLD lld)
    find_package(GTest CONFIG)
    if (UT_TEST_ALL OR FAST_OP_UT)
        add_subdirectory(fast_op_test)
    endif ()
    if (UT_TEST_ALL OR ASCENDC_OP_UT)
        add_subdirectory(ascendc_op_test)
    endif ()
endif()

# testcases for aicore fusion pass
if(UT_TEST_ALL OR PASS_UT)
    add_subdirectory(graph_fusion/ai_core)
endif()

# testcases for aicpu
if(UT_TEST_ALL OR CPU_UT)
    add_subdirectory(aicpu_test)
endif()

# testcases for plugin
if(UT_TEST_ALL OR PLUGIN_UT OR ONNX_PLUGIN_UT)
    add_subdirectory(plugin_test)
endif()

# testcases for binary om
if(UT_TEST_ALL OR OM_UT)
    add_subdirectory(binary_om_test)
endif()

endif()
