# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

if(UT_TEST_ALL OR OP_API_UT)
  file(
    GLOB SUBDIRECTORIES
    LIST_DIRECTORIES true
    RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/*
    )
  foreach(SUBDIR ${SUBDIRECTORIES})
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt)
      add_subdirectory(${SUBDIR})
    endif()
  endforeach()

  ## add runtime so
  file(GLOB empty_runtime_files empty_runtime.cpp)
  add_library(empty_runtime SHARED ${empty_runtime_files})
  set_target_properties(empty_runtime PROPERTIES OUTPUT_NAME "runtime")

  ## add ascend_dump so
  file(GLOB empty_adump_files empty_adump.cpp)
  add_library(empty_ascend_dump SHARED ${empty_adump_files})
  set_target_properties(empty_ascend_dump PROPERTIES OUTPUT_NAME "ascend_dump")
  target_include_directories(empty_ascend_dump PRIVATE
    ${ASCEND_DIR}/include
    ${ASCEND_DIR}/include/experiment/adump/external
    ${ASCEND_DIR}/include/experiment/runtime
    ${ASCEND_DIR}/include/experiment/msprof
    ${ASCEND_DIR}/opensdk/opensdk/include/metadef/external
    ${ASCEND_DIR}/opensdk/opensdk/include/metadef
  )
  target_link_libraries(empty_ascend_dump PRIVATE
    $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
  )

  ## add opapi so
  add_library(${OPHOST_NAME}_opapi SHARED
          $<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>
          )
  target_link_libraries(${OPHOST_NAME}_opapi PRIVATE
          $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
          )

  ## add opapi ut L2 obj
  set(OP_API_UT_COMMON_INC ${CMAKE_CURRENT_SOURCE_DIR}/framework/op_api_ut_common/inc)
  add_library(${OP_API_MODULE_NAME}_cases_obj OBJECT)
  target_include_directories(${OP_API_MODULE_NAME}_cases_obj PRIVATE
          ${JSON_INCLUDE_DIR}
          ${ASCEND_DIR}/include
          ${ASCEND_DIR}/include/aclnn
          ${ASCEND_DIR}/include/aclnnop
          ${OP_API_UT_COMMON_INC}
          ${HI_PYTHON_INC}
          ${ASCEND_DIR}/include/experiment/runtime/
          ${ASCEND_DIR}/include/experiment/msprof
          )
  target_link_libraries(${OP_API_MODULE_NAME}_cases_obj PRIVATE
          $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
          gtest
          )

  ## make ophost ut exe
  set(OP_API_UT_EXE ${PKG_NAME}_op_api_ut)
  add_executable(${OP_API_UT_EXE}
          ut_main.cpp
          $<TARGET_OBJECTS:${OP_API_MODULE_NAME}_cases_obj>
          )
  add_dependencies(${OP_API_UT_EXE}
          empty_runtime
          empty_ascend_dump
          )
  target_compile_definitions(${OP_API_UT_EXE} PRIVATE
          LOG_CPP
          )
  target_compile_options(${OP_API_UT_EXE} PUBLIC -fPIE -fno-access-control)
  target_include_directories(${OP_API_UT_EXE} PRIVATE
          ${OP_API_UT_COMMON_INC}
          ${HI_PYTHON_INC}
          ${ASCEND_DIR}/include/experiment/msprof
          ${ASCEND_DIR}/opensdk/opensdk/include/runtime
          )
  target_link_directories(${OP_API_UT_EXE} PRIVATE
          ${ASCEND_DIR}/opensdk/opensdk/lib
          )
  target_link_libraries(${OP_API_UT_EXE} PRIVATE
          $<BUILD_INTERFACE:intf_llt_pub_asan_cxx17>
          -Wl,--whole-archive
          -Wl,--as-needed
              op_api_ut_common
              ${OPHOST_NAME}_opapi
              nnopbase
              platform
          -Wl,--no-as-needed
          runtime_stub
          platform_stub
          gtest
          -Wl,--no-whole-archive
          )

  ## exec ophost ut exe
  if(ENABLE_UT_EXEC)
    if(ENABLE_ASAN)
      add_custom_command(
          TARGET ${OP_API_UT_EXE}
          POST_BUILD
          COMMAND
              ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH}
              LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libasan.so.5:/usr/lib/x86_64-linux-gnu/libstdc++.so.6 ASAN_OPTIONS=detect_leaks=0
              ${PRELOAD} ./${OP_API_UT_EXE}
              COMMENT "Run ops op_api utest with asan"
      )
    else()
      add_custom_command(
              TARGET ${OP_API_UT_EXE}
              POST_BUILD
              COMMAND
              ${CMAKE_COMMAND} -E env LD_LIBRARY_PATH=$ENV{LD_LIBRARY_PATH} ./${OP_API_UT_EXE}
              COMMENT "Run ops op_api utest"
      )
    endif()
  endif()
endif()
