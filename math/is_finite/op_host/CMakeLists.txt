#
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

message(STATUS "=== Debug: start ops.math.is_finite.op_host.CMakeLists.txt ")
file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

#add_library(${GRAPH_PLUGIN_NAME}_infer_objs OBJECT)
#add_library(${GRAPH_PLUGIN_NAME}_pass_objs OBJECT)
#add_library(${GRAPH_PLUGIN_NAME}_fallback_objs OBJECT)
add_library(${OPHOST_NAME}_infershape_objs OBJECT)
add_library(${OPHOST_NAME}_tiling_objs OBJECT)
add_library(${OPHOST_NAME}_opdef_objs OBJECT)

target_sources(${OPHOST_NAME}_opdef_objs PRIVATE is_finite_def.cpp)
target_sources(${OPHOST_NAME}_infershape_objs PRIVATE is_finite_infer.cpp)
target_sources(${OPHOST_NAME}_tiling_objs PRIVATE is_finite_tiling.cpp is_finite_tiling_arch35.cpp)