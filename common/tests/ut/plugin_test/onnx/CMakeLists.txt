# Copyright 2021 Huawei Technologies Co., Ltd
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

########### START Cpp onnx plugin test ################
file(GLOB PLUGIN_TC_FILES *plugin.cpp)

add_executable(ops_cpp_onnx_plugin_utest
        ${PLUGIN_TC_FILES}
        )

target_include_directories(ops_cpp_onnx_plugin_utest PRIVATE
        ${GTEST_INCLUDE}
        ${METADEF_INCLUDE}/graph
        ${METADEF_INCLUDE}/inc/external
        )

target_compile_definitions(ops_cpp_onnx_plugin_utest PRIVATE
        _GLIBCXX_USE_CXX11_ABI=0
        )

if(NOT ${CMAKE_BUILD_MODE} STREQUAL "FALSE")
   set(compile_opt_mode ${CMAKE_BUILD_MODE})
else()
   set(compile_opt_mode -g)
endif()

target_compile_options(ops_cpp_onnx_plugin_utest PUBLIC
        ${compile_opt_mode}
        $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer -g>
        -Dgoogle=ascend_private
        )

target_link_libraries(ops_cpp_onnx_plugin_utest PRIVATE
        $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address>
        -Wl,--whole-archive
        ops_all_onnx_plugin_llt
        opsproto_llt_onnx
        fmk_onnx_parser
        parser_common
        -Wl,--no-whole-archive
        GTest::gtest
        GTest::gtest_main
        opp_registry
        metadef
        )
########### END Cpp onnx plugin test ################

########### START Python onnx plugin test library  ##########
add_library(onnx_plugin_py SHARED
        ${PY_PLUGIN_SRCS_DIR}/node_pattern_builder.cc
        ${PY_PLUGIN_SRCS_DIR}/plugin_params.cc
        ${PY_PLUGIN_SRCS_DIR}/node_checker.cc
        ${PY_PLUGIN_SRCS_DIR}/onnx_plugin_py.cc)

target_include_directories(onnx_plugin_py PRIVATE
        ${GTEST_INCLUDE}
        ${OPS_BUILTIN_TEST_DIR}/ut/plugin_test/common
        )

target_compile_definitions(onnx_plugin_py PRIVATE
        _GLIBCXX_USE_CXX11_ABI=0
        )

set_target_properties(onnx_plugin_py PROPERTIES CXX_STANDARD 17)

target_compile_options(onnx_plugin_py PUBLIC
        -g
        $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address -fsanitize-recover=address,all -fno-omit-frame-pointer -g>
        -Dgoogle=ascend_private
        )

target_link_libraries(onnx_plugin_py PRIVATE
        $<$<STREQUAL:${ENABLE_ASAN},true>:-fsanitize=address>
        -Wl,--whole-archive
        json
        ops_all_onnx_plugin_llt
        fmk_onnx_parser
        graph_dsl
        -Wl,--no-whole-archive
        )

target_link_libraries(onnx_plugin_py PUBLIC
        -Wl,--whole-archive
        op_meta_repo
        -Wl,--no-whole-archive)
########### END Python onnx plugin test library  ##########

########### START Pytest of onnx plugin test  ############
add_custom_target(ops_plugin_onnx_pytest DEPENDS onnx_plugin_py)
########### END Pytest of onnx plugin test    ############

if(NOT UT_NO_EXEC)
    if(${ENABLE_ASAN} STREQUAL "true")
      execute_process(
        COMMAND ${CMAKE_C_COMPILER} -print-file-name=libasan.so
        OUTPUT_VARIABLE LIBASAN_PATH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE result
      )
      if(NOT result EQUAL 0)
        message(FATAL_ERROR "compiler not support asan, please disable asan")
      endif()
        add_custom_command(
                TARGET ops_cpp_onnx_plugin_utest POST_BUILD
                COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_ATC_DIR}:${OPENSDK_DIR}/lib:${OPENSDK_DIR}/lib/stub &&
                        LD_PRELOAD=${LIBASAN_PATH}:/usr/lib/x86_64-linux-gnu/libasan.so.4:/usr/lib/x86_64-linux-gnu/libstdc++.so.6 ASAN_OPTIONS=detect_leaks=0 ./ops_cpp_onnx_plugin_utest
                COMMENT "Run ops onnx plugin cpp utest with asan"
        )
        add_custom_command(
                TARGET ops_plugin_onnx_pytest POST_BUILD
                COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_ATC_DIR}:${OPENSDK_DIR}/lib:${OPENSDK_DIR}/lib/stub &&
                        export LD_PRELOAD=${LIBASAN_PATH}:/usr/lib/x86_64-linux-gnu/libasan.so.4:/usr/lib/x86_64-linux-gnu/libstdc++.so.6 &&
                        export ASAN_OPTIONS=detect_leaks=0 &&
                        pytest -s ${CMAKE_CURRENT_SOURCE_DIR}/test*plugin.py ${CMAKE_CURRENT_SOURCE_DIR}/test*sample.py
                COMMENT "Run ops onnx plugin pytest with asan"
        )
    else()
        add_custom_command(
                TARGET ops_cpp_onnx_plugin_utest POST_BUILD
                COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_ATC_DIR}:${OPENSDK_DIR}/lib:${OPENSDK_DIR}/lib/stub &&
                        ./ops_cpp_onnx_plugin_utest
                COMMENT "Run ops onnx plugin cpp utest"
        )
        add_custom_command(
                TARGET ops_plugin_onnx_pytest POST_BUILD
                COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_ATC_DIR}:${OPENSDK_DIR}/lib:${OPENSDK_DIR}/lib/stub &&
                        pytest -s ${CMAKE_CURRENT_SOURCE_DIR}/test*plugin.py ${CMAKE_CURRENT_SOURCE_DIR}/test*sample.py
                COMMENT "Run ops onnx plugin pytest"
        )
    endif()
endif()
if(${VALGRIND} STREQUAL "true")
    add_custom_command(
            TARGET ops_cpp_onnx_plugin_utest POST_BUILD
            COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_ATC_DIR}:${OPENSDK_DIR}/lib:${OPENSDK_DIR}/lib/stub && valgrind --undef-value-errors=no --leak-check=full ./ops_cpp_onnx_plugin_utest
            COMMENT "Run ops onnx plugin cpp utest by valgrind"
            )
endif()
