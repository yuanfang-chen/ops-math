#
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
#/

add_library(${OPHOST_NAME}_opapi_objs OBJECT)
file(GLOB CPP_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
target_sources(${OPHOST_NAME}_opapi_objs PRIVATE ${CPP_SOURCES})

#message(STATUS "=== Debug: start ops.math.is_finite.op_host.op_api.CMakeLists.txt ")
#file(GLOB CURRENT_DIRS LIST_DIRECTORIES true ${CMAKE_CURRENT_SOURCE_DIR}/*)
#list(REMOVE_ITEM CURRENT_DIRS "tests")
#foreach(SUB_DIR ${CURRENT_DIRS})
#  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
#    add_subdirectory(${SUB_DIR})
#  endif()
#endforeach()
#
#target_sources(opapi_l0_objs PRIVATE is_finite.cpp)
#target_sources(opapi_l2_objs PRIVATE aclnn_is_finite.cpp)
#target_sources(aclnn_math_objs PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#
#if(FALSE)
#if(ENABLE_TEST STREQUAL "")
#  if(("${COMPILER_TYPE}" STREQUAL "llvm") AND ("${PRODUCT_SIDE}" STREQUAL "device"))
#    # 参考原编译参数_aos_opapi_files, 需要增加 L2, L0
#    target_sources(opapi PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#  else()
#    # 参考原编译参数_opapi_files, 需要增加 L2, L0
#    if(BUILD_OPEN_PROJECT)
#      # todo: UT需要增加桩函数定义文件  ../tests/ut/op_api_test/ut/l2/aclnn_inner_mock.cpp
#      target_sources(opapi PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#    else()
#      target_sources(opapi PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#    endif()
#  endif()
#  # todo: 是否增加头文件待定
#  target_include_directories(opapi PRIVATE ${_opapi_include}
#                             ${OPS_DIR}/built-in/op_api/inc/level2
#                             ${OPS_DIR}/built-in/op_api/inc/level0)
#  if(NOT BUILD_OPEN_PROJECT)
#    add_custom_target(preprocess_for_static
#      COMMAND echo "Start insert head-file to api l0 code for Static Compile"
#      COMMAND ${HI_PYTHON} -B ${OPS_DIR}/built-in/kernel/binary_script/build_opp_kernel_static.py InsertIni -p=${OPS_DIR}/math/is_finite/op_host/op_api
#    )
#    # 需要增加L0, L2只需要增加自己所属的领域(todo: 是否引用acl_op_math_builtin，待定)
#    target_sources(aclnn_math_static PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#    # target_sources(aclnn_math_static PRIVATE aclnn_is_finite.cpp is_finite.cpp $<TARGET_OBJECTS:acl_op_math_builtin>)
#    # target_compile_definitions(aclnn_math_static PRIVATE ACLNN_WITH_BINARY)
#    add_dependencies(aclnn_math_static preprocess_for_static)
#    target_include_directories(aclnn_math_static PRIVATE
#                               ${_opapi_include}
#                               ${TOP_DIR}/output/${PRODUCT}/aclnnop_resource
#                               ${CMAKE_CURRENT_BINARY_DIR}/inc
#                               ${OPS_DIR}/built-in/op_api/inc/level2
#                               ${OPS_DIR}/built-in/op_api/inc/level0)
#    # target_include_directories(aclnn_math_static PRIVATE ${_opapi_include}
#    #                            ${OPS_DIR}/built-in/op_api/inc/level2
#    #                            ${OPS_DIR}/built-in/op_api/inc/level0)
#  endif()
#
#  # 参考文件stress_detect_files.cmake，有就加，没有就不加
#  # target_sources(opapi_detect PRIVATE ${_opapi_detect_files})
#  # target_include_directories(opapi_detect PRIVATE ${_opapi_include})
#
#  # 属于哪个领域就加到哪个领域
#  target_sources(aclnn_math PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#  target_include_directories(aclnn_math PRIVATE
#                             ${_opapi_include}
#                             ${OPS_DIR}/built-in/op_api/inc/level2
#                             ${OPS_DIR}/built-in/op_api/inc/level0)
#
#elseif(UT_TEST_ALL OR OP_API_UT)
#  # 参考原编译参数_aos_opapi_files，有就加，没有就不加
#  if(("${COMPILER_TYPE}" STREQUAL "llvm") AND ("${PRODUCT_SIDE}" STREQUAL "device"))
#    target_sources(opapi_llt PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#    target_include_directories(opapi_llt PRIVATE
#                               ${OPS_DIR}/built-in/op_api/inc/level2
#                               ${OPS_DIR}/built-in/op_api/inc/level0)
#  else()
#    target_sources(opapi_llt PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#    target_include_directories(opapi_llt PRIVATE
#                               ${OPS_DIR}/built-in/op_api/inc/level2
#                               ${OPS_DIR}/built-in/op_api/inc/level0)
#    # target_sources(opapi_llt PRIVATE aclnn_is_finite.cpp is_finite.cpp ../tests/ut/op_api_test/ut/l2/aclnn_inner_mock.cpp)
#  endif()
#  # 以下四个，加到自己所属的领域
#  # target_sources(aclnn_ops_infer_llt PRIVATE ${_aclnn_ops_infer_files} ${_aclnn_common_l0_files})
#  # target_sources(aclnn_ops_train_llt PRIVATE ${_aclnn_ops_train_files} ${_aclnn_common_l0_files})
#  target_sources(aclnn_math_llt PRIVATE aclnn_is_finite.cpp is_finite.cpp)
#  target_include_directories(aclnn_math_llt PRIVATE
#                               ${OPS_DIR}/built-in/op_api/inc/level2
#                               ${OPS_DIR}/built-in/op_api/inc/level0)
#  # target_sources(aclnn_rand_llt PRIVATE ${_aclnn_rand_files} ${_aclnn_common_l0_files})
#
#  # target_include_directories(opapi_llt PUBLIC
#  #   ${CMAKE_CURRENT_SOURCE_DIR}/../tests/ut/op_api_test/ut/l2
#  #   ${_opapi_include}
#  # )
#  # target_include_directories(aclnn_ops_infer_llt PUBLIC ${_opapi_include})
#  # target_include_directories(aclnn_ops_train_llt PUBLIC ${_opapi_include})
#  # target_include_directories(aclnn_math_llt PUBLIC ${_opapi_include})
#  # target_include_directories(aclnn_rand_llt PUBLIC ${_opapi_include})
#
#endif()
#endif()