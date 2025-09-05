# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

function(add_optiling_ut_modules OP_TILING_MODULE_NAME)
    ## set variables
    set(UT_COMMON_INC ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/common)

    ## add op tiling ut common obj
    add_library(${OP_TILING_MODULE_NAME}_common_obj OBJECT)

    ## add op tiling ut test cases obj
    add_library(${OP_TILING_MODULE_NAME}_cases_obj OBJECT)
    target_include_directories(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
        ${UT_COMMON_INC}
        ${JSON_INCLUDE_DIR}
        ${GTEST_INCLUDE}
        ${ASCEND_DIR}/include
        ${ASCEND_DIR}/include/base/context_builder
    )
    target_link_libraries(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
        $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
        json
        gtest
    )

    ## add op tiling ut static lib
    add_library(${OP_TILING_MODULE_NAME}_static_lib STATIC)
    target_link_libraries(${OP_TILING_MODULE_NAME}_static_lib PRIVATE
        ${OP_TILING_MODULE_NAME}_common_obj
        ${OP_TILING_MODULE_NAME}_cases_obj
    )
endfunction()

function(add_infershape_ut_modules OP_INFERSHAPE_MODULE_NAME)
    ## set variables
    set(UT_COMMON_INC ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/common)

    ## add op infershape ut common obj
    add_library(${OP_INFERSHAPE_MODULE_NAME}_common_obj OBJECT)

    ## add op infershape ut test cases obj
    add_library(${OP_INFERSHAPE_MODULE_NAME}_cases_obj OBJECT)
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

    ## add op infershape ut static lib
    add_library(${OP_INFERSHAPE_MODULE_NAME}_static_lib STATIC)
    target_link_libraries(${OP_INFERSHAPE_MODULE_NAME}_static_lib PRIVATE
        ${OP_INFERSHAPE_MODULE_NAME}_common_obj
        ${OP_INFERSHAPE_MODULE_NAME}_cases_obj
    )
endfunction()

function(add_opapi_ut_modules OP_API_MODULE_NAME)
    ## find HI_PYTHON_INC
    find_package(Python3 3.7 COMPONENTS Interpreter)
    set(HI_PYTHON ${Python3_EXECUTABLE})
    message(STATUS "HI_PYTHON = ${Python3_EXECUTABLE}")

    macro(get_python)
        execute_process(COMMAND ${HI_PYTHON} -c "import sys; print(sys.executable)"
                RESULT_VARIABLE result
                OUTPUT_VARIABLE _TEMP_PYTHON_PATH
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (result)
            set(FATAL_ERROR "Please install python3 software first.")
        endif()

        execute_process(COMMAND ${HI_PYTHON} -c "import sysconfig; print(sysconfig.get_config_var('INCLUDEPY'))"
                RESULT_VARIABLE result
                OUTPUT_VARIABLE HI_PYTHON_INC_TEMP
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (result)
            set(HI_PYTHON_INC_TEMP "unknown")
        endif()

        execute_process(COMMAND ${HI_PYTHON} -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"
                RESULT_VARIABLE result
                OUTPUT_VARIABLE HI_PYTHON_LIBDIR
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (result)
            set(HI_PYTHON_LIBDIR ".")
        endif()

        execute_process(COMMAND ${HI_PYTHON} -c "import sysconfig; print(sysconfig.get_config_var('BLDLIBRARY'))"
                RESULT_VARIABLE result
                OUTPUT_VARIABLE HI_PYTHON_LIB_TEMP
                OUTPUT_STRIP_TRAILING_WHITESPACE)
        if (result)
            set(HI_PYTHON_LIB_TEMP "")
        endif()
        if(${HI_PYTHON_LIB_TEMP} MATCHES "^lib.*\\.a$")
            set(HI_PYTHON_LIB_TEMP "${HI_PYTHON_LIBDIR}/${HI_PYTHON_LIB_TEMP}")
        else()
            STRING(REPLACE "-L." "-L${HI_PYTHON_LIBDIR}" HI_PYTHON_LIB_TEMP ${HI_PYTHON_LIB_TEMP})
        endif()
    endmacro(get_python)
    get_python()
    message(STATUS "HI_PYTHON_INC_TEMP = ${HI_PYTHON_INC_TEMP}")
    message(STATUS "HI_PYTHON_LIB_TEMP = ${HI_PYTHON_LIB_TEMP}")
    set(HI_PYTHON_INC ${HI_PYTHON_INC_TEMP} PARENT_SCOPE)
    set(HI_PYTHON_LIB ${HI_PYTHON_LIB_TEMP} PARENT_SCOPE)

    ## add opapi ut L2 obj
    set(OP_API_UT_COMMON_INC ${CMAKE_CURRENT_SOURCE_DIR}/tests/ut/op_api/framework/op_api_ut_common/inc)
    add_library(${OP_API_MODULE_NAME}_cases_obj OBJECT)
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

function(add_opkernel_ut_modules OP_KERNEL_MODULE_NAME)
    include(cmake/opkernel_ut.cmake)
endfunction()

function(add_modules_ut_sources)
    set(options OPTION_RESERVED)
    set(oneValueArgs HOSTNAME MODE DIR)
    set(multiValueArgs MULIT_RESERVED)
    cmake_parse_arguments(MODULE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if ("${MODULE_HOSTNAME}" STREQUAL "${OP_TILING_MODULE_NAME}")
        if (TARGET ${MODULE_HOSTNAME}_cases_obj)
            file(GLOB OPHOST_TILING_SRCS ${MODULE_DIR}/test_*_tiling.cpp)
            target_sources(${MODULE_HOSTNAME}_cases_obj ${MODULE_MODE} ${OPHOST_TILING_SRCS})
        endif ()
    endif()
    if ("${MODULE_HOSTNAME}" STREQUAL "${OP_INFERSHAPE_MODULE_NAME}")
        if (TARGET ${MODULE_HOSTNAME}_cases_obj)
            file(GLOB OPHOST_INFERSHAPE_SRCS ${MODULE_DIR}/test_*_infershape.cpp)
            target_sources(${MODULE_HOSTNAME}_cases_obj ${MODULE_MODE} ${OPHOST_INFERSHAPE_SRCS})
        endif ()
    endif()
    if ("${MODULE_HOSTNAME}" STREQUAL "${OP_API_MODULE_NAME}")
        if (TARGET ${MODULE_HOSTNAME}_cases_obj)
            file(GLOB OPAPI_SRCS ${MODULE_DIR}/test_aclnn_*.cpp)
            target_sources(${MODULE_HOSTNAME}_cases_obj ${MODULE_MODE} ${OPAPI_SRCS})
        endif ()
    endif()
endfunction()