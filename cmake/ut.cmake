# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

include_guard(GLOBAL)

if(UT_TEST_ALL OR OP_HOST_UT)
    set(OP_TILING_MODULE_NAME ${PKG_NAME}_op_tiling_ut CACHE STRING "op_tiling ut module name" FORCE)
    set(OP_INFERSHAPE_MODULE_NAME ${PKG_NAME}_op_infershape_ut CACHE STRING "op_infershape ut module name" FORCE)
    function(add_optiling_ut_modules OP_TILING_MODULE_NAME)
        ## add optiling ut common object: math_op_tiling_ut_common_obj
        add_library(${OP_TILING_MODULE_NAME}_common_obj OBJECT)
        file(GLOB OP_TILING_UT_COMMON_SRC
            ${UT_COMMON_INC}/tiling_context_faker.cpp
            ${UT_COMMON_INC}/tiling_case_executor.cpp
        )
        target_sources(${OP_TILING_MODULE_NAME}_common_obj PRIVATE
            ${OP_TILING_UT_COMMON_SRC}
        )
        target_include_directories(${OP_TILING_MODULE_NAME}_common_obj PRIVATE
            ${JSON_INCLUDE_DIR}
            ${GTEST_INCLUDE}
            ${ASCEND_DIR}/include/base/context_builder
        )
        target_link_libraries(${OP_TILING_MODULE_NAME}_common_obj PRIVATE
            $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
            json
            gtest
            c_sec
        )

        ## add optiling ut cases object: math_op_tiling_ut_cases_obj
        if(NOT TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
            add_library(${OP_TILING_MODULE_NAME}_cases_obj OBJECT)
        endif()
        target_include_directories(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
            ${UT_COMMON_INC}
            ${GTEST_INCLUDE}
            ${ASCEND_DIR}/include
            ${ASCEND_DIR}/include/base/context_builder
        )
        target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
            $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
            gtest
        )

        ## add op tiling ut cases static lib: libmath_op_tiling_ut_cases.a
        add_library(${OP_TILING_MODULE_NAME}_cases STATIC)
        target_link_libraries(${OP_TILING_MODULE_NAME}_cases PRIVATE
            ${OP_TILING_MODULE_NAME}_common_obj
            ${OP_TILING_MODULE_NAME}_cases_obj
        )
    endfunction()

    function(add_infershape_ut_modules OP_INFERSHAPE_MODULE_NAME)
        ## add opinfershape ut common object: math_op_infershape_ut_common_obj
        add_library(${OP_INFERSHAPE_MODULE_NAME}_common_obj OBJECT)
        file(GLOB OP_INFERSHAPE_UT_COMMON_SRC
            ${UT_COMMON_INC}/infershape_context_faker.cpp
        )
        target_sources(${OP_INFERSHAPE_MODULE_NAME}_common_obj PRIVATE
            ${OP_INFERSHAPE_UT_COMMON_SRC}
        )
        target_include_directories(${OP_INFERSHAPE_MODULE_NAME}_common_obj PRIVATE
            ${ASCEND_DIR}/include/base/context_builder
        )
        target_link_libraries(${OP_INFERSHAPE_MODULE_NAME}_common_obj PRIVATE
            $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
            c_sec
        )

        ## add opinfershape ut cases object: math_op_infershape_ut_cases_obj
        if(NOT TARGET ${OP_INFERSHAPE_MODULE_NAME}_cases_obj)
            add_library(${OP_INFERSHAPE_MODULE_NAME}_cases_obj OBJECT)
        endif()
        target_include_directories(${OP_INFERSHAPE_MODULE_NAME}_cases_obj PRIVATE
            ${UT_COMMON_INC}
            ${GTEST_INCLUDE}
            ${ASCEND_DIR}/include/
            ${ASCEND_DIR}/include/base/context_builder
        )
        target_link_libraries(${OP_INFERSHAPE_MODULE_NAME}_cases_obj PRIVATE
            $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
            gtest
        )

        ## add op infershape ut cases static lib: libmath_op_infershape_ut_cases.a
        add_library(${OP_INFERSHAPE_MODULE_NAME}_cases STATIC)
        target_link_libraries(${OP_INFERSHAPE_MODULE_NAME}_cases PRIVATE
            ${OP_INFERSHAPE_MODULE_NAME}_common_obj
            ${OP_INFERSHAPE_MODULE_NAME}_cases_obj
        )
    endfunction()
endif()

if(UT_TEST_ALL OR OP_API_UT)
    set(OP_API_MODULE_NAME ${PKG_NAME}_op_api_ut CACHE STRING "op_api ut module name" FORCE)
    function(add_opapi_ut_modules OP_API_MODULE_NAME)
        ## add opapi ut L2 obj
        if(NOT TARGET ${OP_API_MODULE_NAME}_cases_obj)
            add_library(${OP_API_MODULE_NAME}_cases_obj OBJECT)
        endif()
        target_include_directories(${OP_API_MODULE_NAME}_cases_obj PRIVATE
                ${JSON_INCLUDE_DIR}
                ${HI_PYTHON_INC_TEMP}
                ${OP_API_UT_COMMON_INC}
                ${ASCEND_DIR}/include
                ${ASCEND_DIR}/include/aclnn
                ${ASCEND_DIR}/include/aclnnop
                )
        target_link_libraries(${OP_API_MODULE_NAME}_cases_obj PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
                gtest
                )
    endfunction()
endif()

if(UT_TEST_ALL OR OP_KERNEL_UT)
    include(${PROJECT_SOURCE_DIR}/cmake/opkernel_ut.cmake)
endif()

if(UT_TEST_ALL OR OP_HOST_UT OR OP_API_UT)
    function(add_modules_ut_sources)
        set(options OPTION_RESERVED)
        set(oneValueArgs UT_NAME MODE DIR)
        set(multiValueArgs MULIT_RESERVED)
        cmake_parse_arguments(MODULE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

        if ("${MODULE_UT_NAME}" STREQUAL "${OP_TILING_MODULE_NAME}")
            if (NOT TARGET ${MODULE_UT_NAME}_cases_obj)
                add_library(${MODULE_UT_NAME}_cases_obj OBJECT)
            endif()
            file(GLOB OPHOST_TILING_CASES_SRC ${MODULE_DIR}/test_*_tiling.cpp)
            target_sources(${MODULE_UT_NAME}_cases_obj ${MODULE_MODE} ${OPHOST_TILING_CASES_SRC})
        endif()

        if ("${MODULE_UT_NAME}" STREQUAL "${OP_INFERSHAPE_MODULE_NAME}")
            if (NOT TARGET ${MODULE_UT_NAME}_cases_obj)
                add_library(${MODULE_UT_NAME}_cases_obj OBJECT)
            endif()
            file(GLOB OPHOST_INFERSHAPE_CASES_SRC ${MODULE_DIR}/test_*_infershape.cpp)
            target_sources(${MODULE_UT_NAME}_cases_obj ${MODULE_MODE} ${OPHOST_INFERSHAPE_CASES_SRC})
        endif()

        if ("${MODULE_UT_NAME}" STREQUAL "${OP_API_MODULE_NAME}")
            if (NOT TARGET ${MODULE_UT_NAME}_cases_obj)
                add_library(${MODULE_UT_NAME}_cases_obj OBJECT)
            endif()
            file(GLOB OPAPI_CASES_SRC ${MODULE_DIR}/test_aclnn_*.cpp)
            target_sources(${MODULE_UT_NAME}_cases_obj ${MODULE_MODE} ${OPAPI_CASES_SRC})
        endif()
    endfunction()
endif()