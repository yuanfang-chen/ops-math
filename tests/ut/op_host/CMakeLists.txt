# Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
# This File is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
# Please refer to the Licence for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

cmake_minimum_required(VERSION 3.16)

if(UT_TEST_ALL OR OP_HOST_UT)
    file(GLOB SUBDIRECTORIES LIST_DIRECTORIES true RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
    foreach(SUBDIR ${SUBDIRECTORIES})
        if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt)
            add_subdirectory(${SUBDIR})
        endif()
    endforeach()

    set(OP_HOST_UT_EXE ${PKG_NAME}_op_host_ut)

    add_executable(${OP_HOST_UT_EXE}
        test_op_host_main.cpp
        $<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>
    )

    target_include_directories(${OP_HOST_UT_EXE} PRIVATE
        ${ASCEND_DIR}/include
        ${ASCEND_DIR}/opensdk/opensdk/cmake
        ${ASCEND_DIR}/opensdk/opensdk/json/include
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef/external
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef/external/exe_graph
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef/exe_graph
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef/graph
        ${ASCEND_DIR}/opensdk/opensdk/include/ascendc/include/highlevel_api/tiling
        ${PROJECT_SOURCE_DIR}/include/op_common
        ${PROJECT_SOURCE_DIR}/include/op_common/op_host
        ${PROJECT_SOURCE_DIR}/common/inc
        ${PROJECT_SOURCE_DIR}/tools/tests
        ${PROJECT_SOURCE_DIR}/tools/tests/ut/op_tiling_test
        ${PROJECT_SOURCE_DIR}/tools/tests/common
        ${PROJECT_SOURCE_DIR}/tools/tests/common/utils
        ${PROJECT_SOURCE_DIR}/tools/tests/common/op_tiling
        ${PROJECT_SOURCE_DIR}/tools/tests/common/op_tiling/runtime
        ${PROJECT_SOURCE_DIR}/tools/tests/common/utils_plugin_and_op_proto
        ${PROJECT_SOURCE_DIR}/common/include
        ${OPBASE_INC_DIRS}
        ${PLATFORM_INC_DIRS}
        ${METADEF_INCLUDE_DIRS}
        ${METADEF_DIR}/exe_graph
        ${METADEF_DIR}
        ${GTEST_INCLUDE}
        ${OP_TEST_PLUFIN_AND_PROTO_INCLUDE}
    )

    target_compile_definitions(${OP_HOST_UT_EXE} PRIVATE
        LOG_CPP
    )

    target_compile_options(${OP_HOST_UT_EXE} PUBLIC
        -fPIE
        -fno-access-control
    )

    target_link_libraries(${OP_HOST_UT_EXE} PRIVATE
        $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
        -Wl,--whole-archive
        ${OP_TILING_MODULE_NAME}_static_lib
        -Wl,--no-whole-archive
        ${COMMON_NAME}_obj
        exe_graph
        graph_base
        gtest
        platform
        register
        opsbase
        tiling_api
        dlog
        dl
    )

    if(ENABLE_UT_EXEC)
        if(${ENABLE_ASAN} STREQUAL "true")
            add_custom_command(
                TARGET ${OP_HOST_UT_EXE} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} &&
                LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libasan.so.4:/usr/lib/x86_64-linux-gnu/libstdc++.so.6 ASAN_OPTIONS=detect_leaks=0 ./${OP_HOST_UT_EXE}
                COMMENT "Run ops op_host utest with asan"
            )
        else()
            add_custom_command(
                TARGET ${OP_HOST_UT_EXE} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} ./${OP_HOST_UT_EXE}
                COMMENT "Run ops op_host utest"
            )
        endif()
    endif()

    if(${VALGRIND} STREQUAL "true")
        add_custom_command(
            TARGET ${OP_HOST_UT_EXE} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} &&
            valgrind --undef-value-errors=no --leak-check=full ./${OP_HOST_UT_EXE}
            COMMENT "Run ops op_host utest by valgrind"
        )
    endif()
endif()
