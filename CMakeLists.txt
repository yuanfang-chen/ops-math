# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

cmake_minimum_required(VERSION 3.16)
set(PKG_NAME math)
project(${PKG_NAME})
set(OPS_MATH_DIR ${CMAKE_CURRENT_SOURCE_DIR})

#外部传参
if(NOT ${CMAKE_BUILD_MODE} STREQUAL "FALSE")
  set(COMPILE_OP_MODE ${CMAKE_BUILD_MODE})
else()
  if(UT_TEST_ALL OR PROTO_UT OR PASS_UT OR PLUGIN_UT OR ONNX_PLUGIN_UT OR OP_API_UT OR TILING_UT)
    set(COMPILE_OP_MODE -O0 -g)
  else()
    set(COMPILE_OP_MODE -O2)
  endif()
endif()

#Cmake Compile配置
set(CMAKE_CXX_STANDARD 17 CACHE STRING "c++17 is needed for this project")
include(cmake/dependencies.cmake)
include(cmake/variables.cmake)
include(cmake/func.cmake)
include(cmake/intf_pub_linux.cmake)
if(ENABLE_TEST)
  include(cmake/intf_pub_llt_gccnative.cmake)
endif()

add_subdirectory(math)
add_subdirectory(conversion)

add_library(${OPHOST_NAME} SHARED
  $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
  $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
)

add_library(${OPAPI_NAME} SHARED
  $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
)

if(FALSE)
link_directories(${ASCEND_DIR}/lib64)

if(TARGET ${COMMON_NAME}_objs)
  target_link_libraries(${COMMON_NAME}_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>)
  add_library(${COMMON_NAME} SHARED
      $<$<BOOL:$<TARGET_OBJECTS:${COMMON_NAME}_objs>>:$<TARGET_OBJECTS:${COMMON_NAME}_objs>>
      )
  target_link_libraries(${COMMON_NAME} PRIVATE
      c_sec
      -Wl,--no-as-needed
      register
      -Wl,--as-needed
      exe_graph
      -Wl,--whole-archive
      tiling_api
      -Wl,--no-whole-archive
      )
endif()

target_link_libraries(${OPHOST_NAME} PRIVATE
    c_sec
    -Wl,--no-as-needed
    register
    -Wl,--as-needed
    exe_graph
    -Wl,--whole-archive
    tiling_api
    -Wl,--no-whole-archive
    nnopbase
    $<$<TARGET_EXISTS:${COMMON_NAME}_objs>:${COMMON_NAME}>
    )
endif()