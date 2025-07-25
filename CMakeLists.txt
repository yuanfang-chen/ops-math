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
set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/)
set(CMAKE_MODULE_PATH
    ${CMAKE_MODULE_PATH}
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules)
set(CMAKE_CXX_STANDARD 17 CACHE STRING "c++17 is needed for this project")

string(APPEND CMAKE_CXX_FLAGS " ${COMPILE_OP_MODE}")
string(APPEND CMAKE_CXX_FLAGS " -Wall")
string(APPEND CMAKE_CXX_FLAGS " -Wextra")
string(APPEND CMAKE_CXX_FLAGS " -Wshadow")
string(APPEND CMAKE_CXX_FLAGS " -Wformat=2")
string(APPEND CMAKE_CXX_FLAGS " -Wformat-signedness")
string(APPEND CMAKE_CXX_FLAGS " -fno-common")
string(APPEND CMAKE_CXX_FLAGS " -fPIC")

include(cmake/variables.cmake)
include(cmake/func.cmake)
include(cmake/intf_pub_linux.cmake)
if(ENABLE_TEST)
    include(cmake/intf_pub_llt_gccnative.cmake)
endif()

#find_package(alog MODULE REQUIRED)
#find_package(json MODULE REQUIRED)
# 获取当前目录下的所有子目录, 遍历子目录
file(GLOB SUBDIRECTORIES LIST_DIRECTORIES true RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUBDIR ${SUBDIRECTORIES})
    # 检查子目录中是否存在 CMakeLists.txt
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt)
        message(STATUS "Found CMakeLists.txt in subdirectory: ${SUBDIR}")
        add_subdirectory(${SUBDIR})
    endif()
endforeach()

include_directories(${ASCEND_DIR}/include
        ${ASCEND_DIR}/include/aclnnop
        ${ASCEND_DIR}/include/aclnn
        # aclnn start
        ${ASCEND_DIR}/include/experiment  # fixme
        ${ASCEND_DIR}/include/experiment/platform  # fixme
        ${ASCEND_DIR}/include/experiment/runtime  # fixme
        ${ASCEND_DIR}/include/experiment/msprof  # fixme
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef  # fixme
        ${ASCEND_DIR}/opensdk/opensdk/include/runtime/runtime  # fixme
        # aclnn end
        # infer start
        ${ASCEND_DIR}/include/exe_graph
        ${ASCEND_DIR}/opensdk/opensdk/json/include # fixme
        # infer end
        # tiling start
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef/external # fixme
        ${ASCEND_DIR}/include/tiling
        # tiling end
        ${alog_INCLUDE_DIRS}
        common/include/opapi
        common/include/op_common
        common/include/op_common/log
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

add_library(${OPHOST_NAME} SHARED
        $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_infer_objs>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_infer_objs>>
        $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_pass_objs>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_pass_objs>>
        $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_fallback_objs>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_fallback_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_opdef_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_opdef_objs>>
        )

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