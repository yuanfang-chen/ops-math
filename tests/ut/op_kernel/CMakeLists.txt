cmake_minimum_required(VERSION 3.16)

if(UT_TEST_ALL OR OP_KERNEL_UT)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-access-control")

    find_program(LLVM-LLD lld)
    find_package(GTest CONFIG)

    add_compile_definitions(KERNEL_API=
            __noinline__=)

    file(GLOB ADDITIONAL_FILES
            "*.cc"
            "*.CC"
            "*.cpp"
            "*.CPP")
    set(OP_TILING_ADD_FILES ${ADDITIONAL_FILES})
    list(APPEND OP_TILING_TC_FILES ${OP_TILING_ADD_FILES})
    list(REMOVE_DUPLICATES OP_TILING_TC_FILES)

    set(op_tiling_include
            ${TOP_DIR}/atc/tikcpp/
            ${TOP_DIR}/atc/tikcpp/tikcfw
            ${TOP_DIR}/inc/external/acl
            ${TOP_DIR}/ace/npuruntime/inc
            ${OPS_INCLUDE}
            ${OPS_DIR}/built-in
            ${ACL_EXTERNAL_INCLUDE}
            ${NNOPBASE_INCLUDE}
            ${MSPROF_INCLUDE}
            ${JSON_INCLUDE_DIR}
            ${C_SEC_INCLUDE}
            ${OPS_DIR}
            ${OPS_DIR}/built-in/op_api/inc/
            ${OPS_DIR}/built-in/op_tiling
            ${OPS_DIR}/built-in/op_tiling/runtime
            ${FWKACLLIB_INCLUDE}
            ${METADEF_DIR}
            ${METADEF_INCLUDE}
            ${METADEF_INCLUDE}/common
            ${METADEF_INCLUDE}/common/util
            ${METADEF_INCLUDE}/external
            ${METADEF_INCLUDE}/external/graph
            ${METADEF_INCLUDE}/external/exe_graph
            ${METADEF_INCLUDE}/exe_graph
            ${GRAPHENGINE_INCLUDE}
            ${GRAPHENGINE_INCLUDE}/external
            ${ASCEND_DIR}/include
            )

    set(common_util_files 
            ${OPS_MATH_DIR}/common/src/tiling_base/tiling_util.cpp
            ${OPS_MATH_DIR}/tests/ut/op_kernel/kernel_run_context_faker.cc
            )

    set(dsl_common_tiling_files ${OPS_DIR}/built-in/op_tiling/auto_tiling.cc
            ${OPS_DIR}/built-in/op_tiling/auto_tiling_context.cc
            ${OPS_DIR}/built-in/op_tiling/auto_tiling_rt2.cc
            ${OPS_DIR}/built-in/op_tiling/vector_op_info.cc
            ${OPS_DIR}/built-in/op_tiling/vector_tiling_key.cc
            ${OPS_DIR}/built-in/op_tiling/vector_tiling_rt2.cc
            ${OPS_DIR}/built-in/op_tiling/vector_tiling_util.cc
            ${OPS_DIR}/built-in/op_tiling/vector_tiling.cc
            ${OPS_DIR}/built-in/op_tiling/elewise_v3.cc
            ${OPS_DIR}/built-in/op_tiling/broadcast_v3.cc
            ${OPS_DIR}/built-in/op_tiling/norm.cc
            ${OPS_DIR}/built-in/op_tiling/generic_vector.cc
            ${OPS_DIR}/built-in/op_tiling/gather_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/segment_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/slice_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/transpose_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/concat_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/split_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/tuple_reduce.cc
            ${OPS_DIR}/built-in/op_tiling/sparse_apply.cc
            ${OPS_DIR}/built-in/op_tiling/pooling_grad_with_arg.cc
            ${OPS_DIR}/built-in/op_tiling/pooling.cc
            ${OPS_DIR}/built-in/op_tiling/pooling_grad.cc
            ${OPS_DIR}/built-in/op_tiling/pooling_with_arg_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/pooling_with_arg_dsl_nd.cc
            ${OPS_DIR}/built-in/op_tiling/sort_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/resize_forward_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/scatter_dsl.cc
            ${OPS_DIR}/built-in/op_tiling/avg_pool_update.cc
            ${OPS_DIR}/built-in/op_tiling/fusion.cc
            ${OPS_DIR}/built-in/op_tiling/reduce_tiling_v3.cc
            ${OPS_DIR}/built-in/op_tiling/reduce_tiling_v3_compile_info.cc
            )

    SET(PRIVATE_L
            c_sec
            mmpa
            error_manager
            pem_davinci
            tikicpulib::ascend910B1
            pthread
            )

    SET(PRIVATE_L_NO_TIKICPULIB
            c_sec
            mmpa
            error_manager
            pem_davinci
            pthread
            )
    set(include_dirs ${ASCEND_DIR}/runtime/highlevel_api
            ${ASCEND_DIR}/include/ascendc/highlevel_api
            ${ASCEND_DIR}/opensdk/opensdk/gtest/include
            ${ASCEND_DIR}/compiler/tikcpp/tikcfw
            ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
            ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
            ${CANN_ROOT}/ops/built-in/tbe/impl/ascendc/common/
            ${CANN_ROOT}/ops/built-in/tests/ut/op_tiling_test
            ${CMAKE_CURRENT_SOURCE_DIR}/
            ${CANN_ROOT}/ops/built-in/tbe/impl/ascendc/allto_all_all_gather_batch_mat_mul
            ${CANN_ROOT}/ops/common
            ${CANN_ROOT}/ops/conv
            )

    include_directories(
            ${include_dirs}
    )

    add_library(tiling_test_common OBJECT
            ${OP_TEST_PLUFIN_AND_PROTO_SOURCE}
            ${common_util_files}
            ${CMAKE_CURRENT_SOURCE_DIR}/tiling_test_help.cpp
            )

    target_include_directories(tiling_test_common PRIVATE
            ${ASCEND_DIR}/opensdk/opensdk/include/metadef/external
            ${ASCEND_DIR}/opensdk/opensdk/include/metadef/
            ${ASCEND_DIR}/ops/built-in/op_proto/inc
            ${ASCEND_DIR}/opensdk/opensdk/include/metadef/exe_graph/
            ${ASCEND_DIR}/opensdk/opensdk/include/metadef/graph
            ${OPS_MATH_DIR}/common/include
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/ascendc/include/highlevel_api/tiling
        
            ${OPS_DIR}/built-in/utils
            ${OPS_DIR}/built-in/op_proto/inc
            ${METADEF_DIR}/exe_graph
            ${METADEF_DIR}
            ${GTEST_INCLUDE}
            ${OP_TEST_PLUFIN_AND_PROTO_INCLUDE}
            ${op_tiling_include}
            ${OPS_DIR}/built-in/tests/ut/op_tiling_test
            )

    set(op_tiling_link_libs
            -Wl,--no-as-needed
            graph
            graph_base
            exe_graph
            platform
            register
            opp_registry
            dlog
            error_manager
            -Wl,--as-needed
            -Wl,--whole-archive
            tiling_api
            -Wl,--no-whole-archive
            c_sec
            json
            platform
            )

    set(tiling_ut_link_libs 
            ${op_tiling_link_libs}
            exe_graph
            rt
            dl
            error_manager
            $<BUILD_INTERFACE:intf_llt_pub>
            )

    target_link_directories(tiling_test_common PUBLIC 
            ${ASCEND_DIR}/${SYSTEM_PREFIX}/lib64
            )
    target_link_libraries(tiling_test_common PUBLIC
            ${tiling_ut_link_libs}
            )

    find_program(LLVM-LLD lld)
    find_package(GTest CONFIG)

    add_compile_definitions(KERNEL_API=
            __noinline__=)

    file(GLOB AllCase RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
    file(GLOB AllCaseV1 ${PROJECT_SOURCE_DIR}/ops/*/*/tests/ut/fast_op_test)
    set(testCase "")
    set(socVersions ${fastOpTestSocVersions})

    function(get_new_ut_path op_name result)
        # 新的UT路径
        file(GLOB ut_cmake_file "${CANN_ROOT}/ops/*/${op_name}/tests/ut/op_kernel/CMakeLists.txt")
        if (ut_cmake_file)
            get_filename_component(dir_name ${ut_cmake_file} DIRECTORY)
            set(${result} ${dir_name} PARENT_SCOPE)
        endif()
    endfunction()

    if (FAST_OP_COMPONENTS)
        set(tempCaseV1 ${AllCaseV1})
        set(AllCase "")
        set(AllCaseV1 "")
        string(REPLACE "," ";" tempCase ${FAST_OP_COMPONENTS})
        foreach(item ${tempCase})
            get_new_ut_path(${item} new_path)
            if (new_path)
                list(APPEND AllCase "${item}")
                unset(new_path)
            elseif ((IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${item}) AND
            (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${item}/CMakeLists.txt))
                list(APPEND AllCase "${item}")
            else ()
                foreach (item1 ${tempCaseV1})
                    if ("${item1}" MATCHES ".*${item}.*")
                        list(APPEND AllCaseV1 "${item1}")
                        break()
                    endif ()
                endforeach ()
            endif ()
        endforeach()
    endif ()

    foreach(item ${AllCaseV1})
        string(REGEX MATCH "/tests/ut/fast_op_test(/|$)" IS_CONTAINED "${item}")
        if(IS_CONTAINED)
            string(REGEX MATCH "/([^/]+)/tests" match "${item}")
            set(TestDir "${CMAKE_MATCH_1}")
            set(testCase ${testCase} ${TestDir})
            add_subdirectory(${item} ${CMAKE_CURRENT_BINARY_DIR}/${TestDir})
            get_property(subTargets DIRECTORY ${item} PROPERTY BUILDSYSTEM_TARGETS)
            set(item ${TestDir})
        endif()
        foreach (subTarget ${subTargets})
            if (subTarget STREQUAL item)
                continue()
            endif ()
            string(REPLACE "${item}_" "" socVersion ${subTarget})
            list(FIND socVersions "${socVersion}" index)
            if(index EQUAL -1)
                set(socVersions ${socVersions} ${socVersion})
            endif()
            set(case_${socVersion} ${case_${socVersion}} ${item}_${socVersion})
        endforeach ()
    endforeach()

    foreach (item ${AllCase})
        get_new_ut_path(${item} new_path)
        if (new_path OR ((IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${item}) AND
        (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${item}/CMakeLists.txt)))
            set(testCase ${testCase} ${item})
            unset(subTargets)
            if (new_path)
                unset(subTargets)
                get_property(subTargets DIRECTORY ${new_path} PROPERTY BUILDSYSTEM_TARGETS)
                unset(new_path)
            else ()
                add_subdirectory(${item})
                get_property(subTargets DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/${item} PROPERTY BUILDSYSTEM_TARGETS)
            endif ()
            foreach (subTarget ${subTargets})
                if (subTarget STREQUAL item)
                    set(socVersion "Ascend910B1")
                    set(case_${socVersion} ${case_${socVersion}} ${item})
                    list(FIND socVersions "${socVersion}" index)
                    if (index EQUAL -1)
                        set(socVersions ${socVersions} ${socVersion})
                        message("find new soc version kernel ut, version:${socVersion}, target:${subTarget}, op:${item}")
                    endif ()
                else ()
                    # 过滤掉含有test_helper_flag的target，因为test_helper_flag是用于生成测试辅助的target
                    string(FIND "${subTarget}" "${test_helper_flag}" position)
                    if (NOT ${position} EQUAL -1)
                        continue()
                    endif ()
                    string(REPLACE "${item}_" "" socVersion ${subTarget})
                    string(REGEX REPLACE "[A-Za-z0-9_]*ascend" "ascend" socVersion ${socVersion})
                    list(FIND socVersions "${socVersion}" index)
                    if (index EQUAL -1)
                        set(socVersions ${socVersions} ${socVersion})
                        message("find new soc version kernel ut, version:${socVersion}, target:${subTarget}, op:${item}")
                    endif ()
                    set(case_${socVersion} ${case_${socVersion}} ${subTarget})
                endif ()
            endforeach ()
        endif ()
    endforeach ()

    set(testCase "quant_batch_matmul_v3_fp16_pertoken")

    message("fast_op_test cases:${testCase} FAST_OP_COMPONENTS:${FAST_OP_COMPONENTS}")
    list(LENGTH socVersions socVersionCount)
    if(socVersionCount EQUAL 0)
        set(socVersions "Ascend910B1")
    endif()

    set(fastOpUTest "")
    foreach (socVersion ${socVersions})
        set(utTarget fast_op_utest_${socVersion})
        set(fastOpUTest ${fastOpUTest} ${utTarget})
        message("ut target:${utTarget} ${socVersionPath}")
        add_executable(${utTarget} ./test_op_kernel_main.cpp
                ./data_utils.cpp)

        target_compile_options(${utTarget} PRIVATE -g)

        target_compile_definitions(${utTarget} PRIVATE
                _GLIBCXX_USE_CXX11_ABI=0
                $<$<STREQUAL:${BUILD_OPEN_PROJECT},TRUE>:ONLY_COMPILE_OPEN_SRC>
                )

        target_include_directories(${utTarget} PRIVATE
                ${ASCEND_DIR}/opensdk/opensdk/gtest/include
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw/impl
                ${ASCEND_DIR}/compiler/tikcpp/tikcfw/interface
                ${include_dirs}
                )
        set(socVersionCases ${case_${socVersion}})

        message("${utTarget} case:${socVersionCases}")
        if(${socVersion} STREQUAL "Ascend310P1")
            target_link_libraries(${utTarget} PRIVATE
                    $<BUILD_INTERFACE:intf_llt_pub_asan>
                    -Wl,--whole-archive
                    -Wl,--no-as-needed
                    ${socVersionCases}
                    -Wl,--no-as-needed
                    c_sec
                    mmpa
                    error_manager
                    _pvmodel
                    tikicpulib::${socVersion}
                    tikicpulib_stubreg
                    tikicpulib_cceprint
                    tikicpulib_npuchk
                    gtest
                    pthread
                    -Wl,--as-needed
                    -Wl,--no-whole-archive
                    )
            if(TARGET ${test_helper_flag}_fast_op_obj_${socVersion})
                target_link_libraries(${utTarget} PRIVATE ${test_helper_flag}_fast_op_obj_${socVersion})
            endif()
        else()
            target_link_libraries(${utTarget} PRIVATE
                $<BUILD_INTERFACE:intf_llt_pub_asan>
                -Wl,--whole-archive
                -Wl,--no-as-needed
                ${socVersionCases}
                -Wl,--no-as-needed
                graph
                c_sec
                mmpa
                error_manager
                pem_davinci
                tikicpulib::${socVersion}
                tikicpulib_stubreg
                tikicpulib_cceprint
                tikicpulib_npuchk
                gtest
                pthread
                -Wl,--as-needed
                -Wl,--no-whole-archive
                )
            # if(NOT TARGET ${test_helper_flag}_fast_op_obj_${socVersion})
            #     add_library(${test_helper_flag}_fast_op_obj_${socVersion} SHARED)
            #     target_link_libraries(${test_helper_flag}_fast_op_obj_${socVersion}
            #         PRIVATE
            #         gcov
            #         -Wl,--whole-archive
            #         tiling_api
            #         graph_base
            #         register
            #         -Wl,--no-whole-archive
            #     )
            # endif()
            if(TARGET ${test_helper_flag}_fast_op_obj_${socVersion})
                target_link_libraries(${utTarget} PRIVATE -Wl,--no-as-needed ${test_helper_flag}_fast_op_obj_${socVersion})
            endif()
        endif()
        target_link_options(${utTarget} PRIVATE
                $<IF:$<BOOL:${LLVM-LLD}>,-fuse-ld=lld,>
                )

        if(NOT UT_NO_EXEC)
            if(${ENABLE_ASAN} STREQUAL "true")
                if("${CMAKE_HOST_SYSTEM_PROCESSOR}" STREQUAL "x86_64")
                    set(PRELOAD "LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libasan.so.4:/usr/lib/x86_64-linux-gnu/libasan.so.5:/usr/lib/x86_64-linux-gnu/libstdc++.so.6")
                else()
                    set(PRELOAD "LD_PRELOAD=/usr/lib64/libasan.so.4:/usr/lib64/libasan.so.5:/usr/lib64/libstdc++.so.6")
                endif()
                add_custom_command(
                        TARGET ${utTarget} POST_BUILD
                        COMMAND
                        COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_DIR}/compiler/lib64 &&
                        ${PRELOAD} ASAN_OPTIONS=detect_leaks=0 ./${utTarget}
                        COMMENT "Run fast op utest with asan"
                )
            else()
                add_custom_command(
                        TARGET ${utTarget} POST_BUILD
                        COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_OPENSDK_LIB}:${ASCEND_OPENSDK_LIB}/stub && ./${utTarget}
                        COMMENT "Run fast op utest"
                )
            endif()
        endif()
        # if(${VALGRIND} STREQUAL "true")
        #     add_custom_command(
        #             TARGET ${utTarget} POST_BUILD
        #             COMMAND export LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}:${ASCEND_OPENSDK_LIB}:${ASCEND_OPENSDK_LIB}/stub && valgrind --undef-value-errors=no --leak-check=full ./${utTarget}
        #             COMMENT "Run fast op utest with valgrind"
        #     )
        # endif()
    endforeach ()

    add_custom_target(${PKG_NAME}_op_kernel_ut
            DEPENDS ${fastOpUTest})
endif()
