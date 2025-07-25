# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

# 为target link依赖库
# useage: add_modules(MODE SUB_LIBS EXTERNAL_LIBS)
# SUB_LIBS 为内部创建的target, EXTERNAL_LIBS为外部依赖的target
function(add_modules)
    set(oneValueArgs MODE)
    set(multiValueArgs TARGETS SUB_LIBS EXTERNAL_LIBS)

    cmake_parse_arguments(ARGS "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    foreach(target ${ARGS_TARGETS})
        if (TARGET ${target} AND TARGET ${ARGS_SUB_LIBS})
            target_link_libraries(${target} ${ARGS_MODE} ${ARGS_SUB_LIBS})
        endif()
        if (TARGET ${target} AND ARGS_EXTERNAL_LIBS)
            target_link_libraries(${target} ${ARGS_MODE} ${ARGS_EXTERNAL_LIBS})
        endif()
    endforeach()
endfunction()

# 添加infer object
function(add_infer_modules)
    if (NOT TARGET ${OPHOST_NAME}_infer_obj)
        add_library(${OPHOST_NAME}_infer_obj OBJECT)
        set(BUILD_UT OFF CACHE BOOL "No UT Compilation" FORCE)
        if(UT_TEST_ALL OR PROTO_UT OR PASS_UT OR PLUGIN_UT OR ONNX_PLUGIN_UT)
            set(BUILD_UT ON CACHE BOOL "Build InferShape UT Compilation" FORCE)
        endif()
        target_include_directories(${OPHOST_NAME}_infer_obj
                                    PRIVATE ${OP_PROTO_INCLUDE})
        target_compile_definitions(${OPHOST_NAME}_infer_obj
                                    PRIVATE
                                    OPS_UTILS_LOG_SUB_MOD_NAME="OP_PROTO"
                                    $<$<BOOL:${BUILD_UT}>:ASCEND_OPSPROTO_UT>)
        target_compile_options(${OPHOST_NAME}_infer_obj
                                PRIVATE
                                -Dgoogle=ascend_private
                                $<$<NOT:$<BOOL:${BUILD_UT}>>:-DDISABLE_COMPILE_V1>
                                -fvisibility=hidden
                                )
        target_link_libraries(${OPHOST_NAME}_infer_obj
                                PRIVATE
                                $<BUILD_INTERFACE:$<IF:$<BOOL:${BUILD_UT}>, intf_llt_pub_asan_cxx17, intf_pub_cxx17>>
                                $<$<BOOL:${BUILD_OPEN_PROJECT}>:$<BUILD_INTERFACE:alog_headers>>
                                $<$<NOT:$<BOOL:${BUILD_OPEN_PROJECT}>>:$<BUILD_INTERFACE:slog_headers>>
                                alog)
    endif()
endfunction()

# 添加tiling object
function(add_tiling_modules)
    if (NOT TARGET ${OPHOST_NAME}_tiling_obj)
        add_library(${OPHOST_NAME}_tiling_obj OBJECT)
        set(BUILD_UT OFF CACHE BOOL "No UT Compilation" FORCE)
        if(UT_TEST_ALL OR TILING_UT)
            set(BUILD_UT ON CACHE BOOL "Build OpTiling UT Compilation" FORCE)
        endif()
        target_include_directories(${OPHOST_NAME}_tiling_obj
                                    PRIVATE ${OP_TILING_INCLUDE})
        target_compile_definitions(${OPHOST_NAME}_tiling_obj
                                    PRIVATE
                                    OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING"
                                    $<$<BOOL:${BUILD_UT}>:ASCEND_OPTILING_UT>)
        target_compile_options(${OPHOST_NAME}_tiling_obj
                                PRIVATE
                                -Dgoogle=ascend_private
                                $<$<NOT:$<BOOL:${BUILD_UT}>>:-DDISABLE_COMPILE_V1>
                                -fvisibility=hidden
                                -fno-strict-aliasing)
        target_link_libraries(${OPHOST_NAME}_tiling_obj
                                PRIVATE
                                $<BUILD_INTERFACE:$<IF:$<BOOL:${BUILD_UT}>, intf_llt_pub_asan_cxx17, intf_pub_cxx17>>
                                $<$<BOOL:${BUILD_OPEN_PROJECT}>:$<BUILD_INTERFACE:alog_headers>>
                                $<$<NOT:$<BOOL:${BUILD_OPEN_PROJECT}>>:$<BUILD_INTERFACE:slog_headers>>
                                alog
                                ops_utils_tiling
                                tiling_api)
    endif()
endfunction()

# 添加opapi object
function(add_opapi_modules)
    if (NOT TARGET ${OPHOST_NAME}_opapi_obj)
        add_library(${OPHOST_NAME}_opapi_obj OBJECT)
        set(BUILD_UT OFF CACHE BOOL "No UT Compilation" FORCE)
        if(UT_TEST_ALL OR OP_API_UT)
            set(BUILD_UT ON CACHE BOOL "Build OpApi UT Compilation" FORCE)
        endif()
        target_include_directories(${OPHOST_NAME}_opapi_obj
                                    PRIVATE
                                    ${OPAPI_INCLUDE})
        target_compile_options(${OPHOST_NAME}_opapi_obj
                                PRIVATE
                                -Dgoogle=ascend_private
                                -DACLNN_LOG_FMT_CHECK)
        target_link_libraries(${OPHOST_NAME}_opapi_obj
                                PUBLIC
                                $<BUILD_INTERFACE:$<IF:$<BOOL:${BUILD_UT}>, intf_llt_pub_asan_cxx17, intf_pub_cxx17>>
                                PRIVATE
                                $<BUILD_INTERFACE:adump_headers>
                                $<$<NOT:$<BOOL:${BUILD_OPEN_PROJECT}>>:$<BUILD_INTERFACE:slog_headers>>)
    endif()
endfunction()

# useage: add_modules_sources(DIR OPTYPE ACLNNTYPE)
# ACLNNTYPE 支持类型aclnn/aclnn_inner/aclnn_exclude
# OPTYPE 和 ACLNNTYPE 需一一对应
function(add_modules_sources)
    set(oneValueArgs DIR)
    set(multiValueArgs OPTYPE ACLNNTYPE)

    cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    file(GLOB OPINFER_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/*_infershape*.cpp)
    if (OPINFER_SRCS)
        add_infer_modules()
        target_sources(${OPHOST_NAME}_infer_obj PRIVATE ${OPINFER_SRCS})
    endif()

    file(GLOB OPAPI_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/op_api/*.cpp)
    if (OPAPI_SRCS)
        add_opapi_modules()
        target_sources(${OPHOST_NAME}_opapi_obj PRIVATE ${OPAPI_SRCS})
    endif()

    file(GLOB OPTILING_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/*_tiling*.cpp)
    if (OPTILING_SRCS)
        add_tiling_modules()
        target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${OPTILING_SRCS})
    endif()

    if (MODULE_OPTYPE)
        list(LENGTH MODULE_OPTYPE OpTypeLen)
        list(LENGTH MODULE_ACLNNTYPE AclnnTypeLen)
        if(NOT ${OpTypeLen} EQUAL ${AclnnTypeLen})
            message(FATAL_ERROR "OPTYPE AND ACLNNTYPE Should be One-to-One")
        endif()
        math(EXPR index "${OpTypeLen} - 1")
        foreach(i RANGE ${index})
            list(GET MODULE_OPTYPE ${i} OpType)
            list(GET MODULE_ACLNNTYPE ${i} AclnnType)
            if (${AclnnType} STREQUAL "aclnn" OR
                ${AclnnType} STREQUAL "aclnn_inner" OR
                ${AclnnType} STREQUAL "aclnn_exclude")
                file(GLOB OPDEF_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/${OpType}_def*.cpp)
                if (OPDEF_SRCS)
                    target_sources(${OPHOST_NAME}_opdef_${AclnnType}_obj INTERFACE ${OPDEF_SRCS})
                endif()
            else()
                message(FATAL_ERROR "ACLNN TYPE UNSPPORTED, ONLY SUPPORT aclnn/aclnn_inner/aclnn_exclude")
            endif()
        endforeach()
    else()
        file(GLOB OPDEF_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/*_def*.cpp)
        if(OPDEF_SRCS)
            message(FATAL_ERROR
            "Should Manually specify aclnn/aclnn_inner/aclnn_exclude\n"
            "usage: add_modules_sources(DIR dir OPTYPE optypes ACLNNTYPE aclnntypes)\n"
            )
        endif()
    endif()
endfunction()