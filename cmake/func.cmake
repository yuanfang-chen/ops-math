# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

function(add_modules)
    set(oneValueArgs MODE)
    set(multiValueArgs TARGETS SUB_LIBS EXTERNAL_LIBS)

    cmake_parse_arguments(ARGS "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    foreach(target ${ARGS_TARGETS})
        if (TARGET ${target} AND TARGET ${ARGS_SUB_LIBS})
            target_link_libraries(${target} ${ARGS_MODE} ${ARGS_SUB_LIBS})
        endif()
        if (TARGET ${target})
            target_link_libraries(${target} ${ARGS_MODE} ${ARGS_EXTERNAL_LIBS})
        endif()
    endforeach()
endfunction()

function(add_infer_modules host_name)
    if (NOT TARGET ${host_name}_infer_obj)
        add_library(${host_name}_infer_obj OBJECT)
        set(BUILD_UT OFF CACHE BOOL "No UT Compilation" FORCE)
        if(UT_TEST_ALL OR PROTO_UT OR PASS_UT OR PLUGIN_UT OR ONNX_PLUGIN_UT)
            set(BUILD_UT ON CACHE BOOL "Build InferShape UT Compilation" FORCE)
        endif()
        target_include_directories(${host_name}_infer_obj
                                    PRIVATE ${OP_PROTO_INCLUDE})
        target_compile_definitions(${host_name}_infer_obj
                                    PRIVATE
                                    OPS_UTILS_LOG_SUB_MOD_NAME="OP_PROTO"
                                    $<$<BOOL:${BUILD_UT}>:ASCEND_OPSPROTO_UT>)
        target_compile_options(${host_name}_infer_obj
                                PRIVATE
                                -Dgoogle=ascend_private
                                $<$<NOT:$<BOOL:${BUILD_UT}>>:-DDISABLE_COMPILE_V1>
                                ${COMPILE_OP_MODE}
                                -fPIC
                                -fno-common
                                -fvisibility=hidden)
        target_link_libraries(${host_name}_infer_obj
                                PRIVATE
                                $<BUILD_INTERFACE:$<IF:$<BOOL:${BUILD_UT}>, intf_llt_pub_asan_cxx17, intf_pub_cxx17>>
                                $<$<BOOL:${BUILD_OPEN_PROJECT}>:$<BUILD_INTERFACE:alog_headers>>
                                $<$<NOT:$<BOOL:${BUILD_OPEN_PROJECT}>>:$<BUILD_INTERFACE:slog_headers>>
                                alog)
    endif()
endfunction()

function(add_tiling_modules host_name)
    if (NOT TARGET ${host_name}_tiling_obj)
        add_library(${host_name}_tiling_obj OBJECT)
        set(BUILD_UT OFF CACHE BOOL "No UT Compilation" FORCE)
        if(UT_TEST_ALL OR TILING_UT)
            set(BUILD_UT ON CACHE BOOL "Build OpTiling UT Compilation" FORCE)
        endif()
        target_include_directories(${host_name}_tiling_obj
                                    PRIVATE ${OP_TILING_INCLUDE})
        target_compile_definitions(${host_name}_tiling_obj
                                    PRIVATE
                                    OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING"
                                    $<$<BOOL:${BUILD_UT}>:ASCEND_OPTILING_UT>)
        target_compile_options(${host_name}_tiling_obj
                                PRIVATE
                                -Dgoogle=ascend_private
                                $<$<NOT:$<BOOL:${BUILD_UT}>>:-DDISABLE_COMPILE_V1>
                                ${COMPILE_OP_MODE}
                                -fPIC
                                -fvisibility=hidden
                                -fno-strict-aliasing
                                -fno-common)
        target_link_libraries(${host_name}_tiling_obj
                                PRIVATE
                                $<BUILD_INTERFACE:$<IF:$<BOOL:${BUILD_UT}>, intf_llt_pub_asan_cxx17, intf_pub_cxx17>>
                                $<$<BOOL:${BUILD_OPEN_PROJECT}>:$<BUILD_INTERFACE:alog_headers>>
                                $<$<NOT:$<BOOL:${BUILD_OPEN_PROJECT}>>:$<BUILD_INTERFACE:slog_headers>>
                                alog
                                INTERFACE
                                ops_utils_tiling
                                tiling_api)
    endif()
endfunction()

function(add_opapi_modules host_name)
    if (NOT TARGET ${host_name}_opapi_obj)
        add_library(${host_name}_opapi_obj OBJECT)
        set(BUILD_UT OFF CACHE BOOL "No UT Compilation" FORCE)
        if(UT_TEST_ALL OR OP_API_UT)
            set(BUILD_UT ON CACHE BOOL "Build OpApi UT Compilation" FORCE)
        endif()
        target_include_directories(${host_name}_opapi_obj
                                    PRIVATE
                                    ${OPAPI_INCLUDE})
        target_compile_options(${host_name}_opapi_obj
                                PRIVATE
                                -Dgoogle=ascend_private
                                -DACLNN_LOG_FMT_CHECK
                                ${COMPILE_OP_MODE}
                                -fPIC
                                -Werror=format
                                -Werror=format-signedness)
        target_link_libraries(${host_name}_opapi_obj
                                PRIVATE
                                $<BUILD_INTERFACE:$<IF:$<BOOL:${BUILD_UT}>, intf_llt_pub_asan_cxx17, intf_pub_cxx17>>
                                $<BUILD_INTERFACE:adump_headers>
                                $<$<NOT:$<BOOL:${BUILD_OPEN_PROJECT}>>:$<BUILD_INTERFACE:slog_headers>>)
    endif()
endfunction()

function(add_modules_sources)
    set(oneValueArgs HOSTNAME DIR)
    set(multiValueArgs OPTYPE ACLNNTYPE)

    cmake_parse_arguments(MODULE "" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
    file(GLOB OPINFER_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/*_infershape*.cpp)
    if (OPINFER_SRCS)
        add_infer_modules(${MODULE_HOSTNAME})
        target_sources(${MODULE_HOSTNAME}_infer_obj PRIVATE ${OPINFER_SRCS})
    endif()

    file(GLOB OPAPI_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/op_api/*.cpp)
    if (OPAPI_SRCS)
        add_opapi_modules(${MODULE_HOSTNAME})
        target_sources(${MODULE_HOSTNAME}_opapi_obj PRIVATE ${OPAPI_SRCS})
    endif()

    file(GLOB OPTILING_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/*_tiling*.cpp)
    if (OPTILING_SRCS)
        add_tiling_modules(${MODULE_HOSTNAME})
        target_sources(${MODULE_HOSTNAME}_tiling_obj PRIVATE ${OPTILING_SRCS})
    endif()

    if (MODULE_OPTYPE)
        list(LENGTH MODULE_OPTYPE len)
        math(EXPR len "${len} - 1")
        foreach(i RANGE ${len})
            list(GET MODULE_OPTYPE ${i} op_type)
            list(GET MODULE_ACLNNTYPE ${i} aclnn_type)
            if (${aclnn_type} STREQUAL "aclnn" OR
                ${aclnn_type} STREQUAL "aclnn_inner" OR
                ${aclnn_type} STREQUAL "aclnn_exclude")
                file(GLOB OPDEF_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/${op_type}_def*.cpp)
                if (OPDEF_SRCS)
                    target_sources(${MODULE_HOSTNAME}_opdef_${aclnn_type}_obj INTERFACE ${OPDEF_SRCS})
                endif()
            else()
                message(FATAL_ERROR "ACLNN TYPE UNSPPORTED, ONLY SUPPORT aclnn/aclnn_inner/aclnn_exclude")
            endif()
        endforeach()
    else()
        file(GLOB OPDEF_SRCS RELATIVE ${MODULE_DIR} ${MODULE_DIR}/*_def*.cpp)
        set(L2_SRCS ${OPAPI_SRCS})
        set(L0_SRCS ${OPAPI_SRCS})
        list(FILTER L2_SRCS INCLUDE REGEX "aclnn")
        list(FILTER L0_SRCS EXCLUDE REGEX "aclnn")
        if(OPDEF_SRCS)
            if(L2_SRCS AND L0_SRCS)
                # both have L0 and L2, belong to aclnn_exclude
                target_sources(${MODULE_HOSTNAME}_opdef_aclnn_exclude_obj INTERFACE ${OPDEF_SRCS})
            elseif(NOT L2_SRCS AND L0_SRCS)
                # have l0 with no l2, belong to aclnn_exclude
                target_sources(${MODULE_HOSTNAME}_opdef_aclnn_exclude_obj INTERFACE ${OPDEF_SRCS})
            elseif(NOT L2_SRCS AND NOT L0_SRCS)
                # no L0 and L2, belong to aclnn
                target_sources(${MODULE_HOSTNAME}_opdef_aclnn_obj INTERFACE ${OPDEF_SRCS})
            else()
                message(FATAL_ERROR
                "Cannot Automatic Indentify, Should Manually specify aclnn/aclnn_inner/aclnn_exclude\n"
                "usage: add_modules_sources(HOSTNAME hostname MODE mode DIR dir OPTYPE optypes ACLNNTYPE aclnntypes)\n"
                )
            endif()
        endif()
    endif()
endfunction()