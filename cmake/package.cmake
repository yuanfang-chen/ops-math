# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#### CPACK to package run #####

# download makeself package
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/external/makeself-fetch.cmake)

function(pack_custom)
  #### custom package ####
  # modify vendor_name in install.sh and upgrade.sh
  add_custom_command(OUTPUT ${CMAKE_BINARY_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/scripts/upgrade.sh
    COMMAND mkdir -p ${CMAKE_BINARY_DIR}/scripts
    COMMAND cp -r ${CMAKE_SOURCE_DIR}/scripts/custom/* ${CMAKE_BINARY_DIR}/scripts/
    COMMAND sed -i "s/vendor_name=customize-math/vendor_name=${VENDOR_NAME}/g" ${CMAKE_BINARY_DIR}/scripts/*
  )
  add_custom_target(modify_vendor ALL DEPENDS ${CMAKE_BINARY_DIR}/scripts/install.sh ${CMAKE_BINARY_DIR}/scripts/upgrade.sh)
  install(DIRECTORY ${CMAKE_BINARY_DIR}/scripts/ DESTINATION . FILE_PERMISSIONS OWNER_EXECUTE OWNER_READ GROUP_READ)

  get_system_info(SYSTEM_INFO)

  # gen version.info
  add_custom_target(gen_version_info ALL
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/util/gen_version_info.sh ${ASCEND_DIR} ${CMAKE_BINARY_DIR}
  )
  install(FILES ${CMAKE_BINARY_DIR}/version.info
    DESTINATION ${VERSION_INFO_INSTALL_DIR})

  # CPack config
  set(CPACK_PACKAGE_NAME ${CMAKE_PROJECT_NAME})
  set(CPACK_PACKAGE_VERSION ${CMAKE_PROJECT_VERSION})
  set(CPACK_PACKAGE_DESCRIPTION "CPack ops math project")
  set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "CPack ops math project")
  set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")
  set(CPACK_PACKAGE_DIRECTORY ${CMAKE_INSTALL_PREFIX})
  set(CPACK_PACKAGE_FILE_NAME "custom_ops_math_${SYSTEM_INFO}.run")
  set(CPACK_GENERATOR External)
  set(CPACK_CMAKE_GENERATOR "Unix Makefiles")
  set(CPACK_EXTERNAL_ENABLE_STAGING TRUE)
  set(CPACK_EXTERNAL_PACKAGE_SCRIPT ${CMAKE_SOURCE_DIR}/cmake/makeself_custom.cmake)
  set(CPACK_EXTERNAL_BUILT_PACKAGES ${CPACK_PACKAGE_DIRECTORY}/_CPack_Packages/Linux/External/${CPACK_PACKAGE_FILE_NAME}/${CPACK_PACKAGE_FILE_NAME})
  include(CPack)
endfunction()

function(pack_built_in)
  #### built-in package ####
  message(STATUS "System processor: ${CMAKE_SYSTEM_PROCESSOR}")
  if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
      message(STATUS "Detected architecture: x86_64")
      set(ARCH x86_64)
  elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|arm")
      message(STATUS "Detected architecture: ARM64")
      set(ARCH aarch64)
  else ()
      message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR}")
  endif ()
  # 打印路径
  message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
  message(STATUS "CMAKE_SOURCE_DIR = ${CMAKE_SOURCE_DIR}")
  message(STATUS "CMAKE_BINARY_DIR = ${CMAKE_BINARY_DIR}")

  set(script_prefix ${CMAKE_CURRENT_SOURCE_DIR}/package/ops_math/scripts)
  install(DIRECTORY ${script_prefix}/
      DESTINATION ops_math/script
      FILE_PERMISSIONS
      OWNER_READ OWNER_WRITE OWNER_EXECUTE  # 文件权限
      GROUP_READ GROUP_EXECUTE
      WORLD_READ WORLD_EXECUTE
      DIRECTORY_PERMISSIONS
      OWNER_READ OWNER_WRITE OWNER_EXECUTE  # 目录权限
      GROUP_READ GROUP_EXECUTE
      WORLD_READ WORLD_EXECUTE
  )

  install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/package/release/scripts/
      DESTINATION ops_math/script
      FILES_MATCHING
      PATTERN "*"
      PATTERN "user_assets.inc" EXCLUDE
      PATTERN "common_uninstall.sh" EXCLUDE
      PATTERN "common_install.sh" EXCLUDE
      PATTERN "cleanup.sh" EXCLUDE
      PATTERN "install.sh" EXCLUDE
      PATTERN "uninstall.sh" EXCLUDE
      PATTERN "prereq_check.bash" EXCLUDE
      PATTERN "prereq_check.csh" EXCLUDE
      PATTERN "prereq_check.fish" EXCLUDE
      PATTERN "setenv.bash" EXCLUDE
      PATTERN "setenv.csh" EXCLUDE
      PATTERN "setenv.fish" EXCLUDE
  )
  set(COMMON_FILES
      ${CMAKE_BINARY_DIR}/delivery/install_common_parser.sh
      ${CMAKE_BINARY_DIR}/delivery/common_func_v2.inc
      ${CMAKE_BINARY_DIR}/delivery/common_func_v3.inc
      ${CMAKE_SOURCE_DIR}/package/common_installer.inc
      ${CMAKE_SOURCE_DIR}/package/script_operator.inc
      ${CMAKE_SOURCE_DIR}/package/version_cfg.inc
  )

  set(PACKAGE_FILES
      ${COMMON_FILES}
      ${CMAKE_SOURCE_DIR}/package/multi_version.inc
  )
  set(LATEST_MANGER_FILES
      ${COMMON_FILES}
      ${CMAKE_SOURCE_DIR}/package/release/scripts/common_func.inc
      ${CMAKE_SOURCE_DIR}/package/release/scripts/version_compatiable.inc
      ${CMAKE_SOURCE_DIR}/package/release/scripts/check_version_required.awk
  )
  #message(STATUS "LATEST_MANGER_FILES = ${LATEST_MANGER_FILES}")
  #message(STATUS "PACKAGE_FILES = ${PACKAGE_FILES}")
  install(FILES ${PACKAGE_FILES}
      DESTINATION ops_math/script
  )
  install(FILES ${LATEST_MANGER_FILES}
      DESTINATION latest_manager
  )
  install(DIRECTORY ${CMAKE_SOURCE_DIR}/package/latest_manager/scripts/
      DESTINATION latest_manager
  )
  set(BIN_FILES
      ${CMAKE_SOURCE_DIR}/package/ops_math/scripts/prereq_check.bash
      ${CMAKE_SOURCE_DIR}/package/ops_math/scripts/prereq_check.csh
      ${CMAKE_SOURCE_DIR}/package/ops_math/scripts/prereq_check.fish
      ${CMAKE_SOURCE_DIR}/package/ops_math/scripts/setenv.bash
      ${CMAKE_SOURCE_DIR}/package/ops_math/scripts/setenv.csh
      ${CMAKE_SOURCE_DIR}/package/ops_math/scripts/setenv.fish
  )
  install(FILES ${BIN_FILES}
      DESTINATION ops_math/bin
  )

  install(FILES ${CMAKE_BINARY_DIR}/delivery/ops_math/ops_math/scene.info
      DESTINATION ops_math
  )

  set(GENERATE_FILELIST_SCRIPT ${CMAKE_SOURCE_DIR}/package/package.py)
  set(CSV_OUTPUT ${CMAKE_SOURCE_DIR}/build/delivery/filelist.csv)
  message(STATUS "${GENERATE_FILELIST_SCRIPT}")
  execute_process(
      COMMAND python3 ${CMAKE_SOURCE_DIR}/package/package.py --pkg_name ops_math --os_arch linux.${ARCH}
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
      OUTPUT_VARIABLE result
      ERROR_VARIABLE error
      RESULT_VARIABLE code
      OUTPUT_STRIP_TRAILING_WHITESPACE
  )
  message(STATUS "package.py result: ${code}")
  if (NOT code EQUAL 0)
      message(FATAL_ERROR "Filelist generation failed: ${error}")
  else ()
      message(STATUS "Filelist generated successfully: ${result}")

      if (NOT EXISTS ${CSV_OUTPUT})
          message(FATAL_ERROR "Output file not created: ${CSV_OUTPUT}")
      endif ()
  endif ()
  set(OUT_PUT
      ${CMAKE_SOURCE_DIR}/build/delivery/filelist.csv
      ${CMAKE_SOURCE_DIR}/build/delivery/ops_math/version.info
  )
  install(FILES
      ${OUT_PUT}
      DESTINATION .
  )
  install(FILES
      ${CMAKE_SOURCE_DIR}/build/delivery/ops_math/ops_math/scene.info
      DESTINATION ops_math)
  # filelist.csv ./script
  # add_dependencies(install generate_filelist)
  # ============= CPack =============
  set(CPACK_PACKAGE_NAME "${PROJECT_NAME}")
  set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
  set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME}-${CPACK_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}")

  set(CPACK_INSTALL_PREFIX "/")

  set(CPACK_CMAKE_SOURCE_DIR "${CMAKE_SOURCE_DIR}")
  set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")
  set(CPACK_CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
  set(CPACK_CMAKE_CURRENT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
  # set(CPACK_COMPONENTS_ALL runtime documentation)
  set(CPACK_SET_DESTDIR ON)
  set(CPACK_GENERATOR External)
  set(CPACK_EXTERNAL_PACKAGE_SCRIPT "${CMAKE_SOURCE_DIR}/cmake/makeself_built_in.cmake")
  set(CPACK_EXTERNAL_ENABLE_STAGING true)
  set(CPACK_PACKAGE_DIRECTORY "${CMAKE_INSTALL_PREFIX}")
  set(CPACK_EXTERNAL_BUILT_PACKAGES_DIR "${CPACK_PACKAGE_DIRECTORY}/_CPack_Packages/Linux/External/${CPACK_PACKAGE_FILE_NAME}")

  message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
  include(CPack)

###################################################################################################
# build package
###################################################################################################
function(build_package_target)
    cmake_parse_arguments(PACKAGE "" "TARGET" "" ${ARGN})
    cmake_minimum_required(VERSION 3.10)
    project(opp_math_kernel VERSION 1.0.0)
  
    set(ARCH x86_64)
    set(PRODUCT ascend910B)
    message(STATUS "CMAKE_INSTALL_PREFIX = ${CMAKE_INSTALL_PREFIX}")
    message(STATUS "CMAKE_SOURCE_DIR = ${CMAKE_SOURCE_DIR}")
    message(STATUS "CMAKE_BINARY_DIR = ${CMAKE_BINARY_DIR}")

    if(DEFINED ENV{MAKESELF_PATH})
        set(MAKESELF_PATH "$ENV{MAKESELF_PATH}")
        message(STATUS "Using environment variable MAKESELF_PATH: ${MAKESELF_PATH}")
    else()
        set(MAKESELF_PATH "/usr/path" CACHE FILEPATH "Path to makself")
        message(STATUS "Using environment vairable MAKESELF_PATH: ${MAKESELF_PATH}")
    endif()

    if(NOT EXISTS "${MAKESELF_PATH}/makeself.sh")
        message(FATAL_ERROR "Script not found at: ${MAKESELF_PATH}/makeself.sh\n"
            "Set environment variable: export MAKESELF_PATH=/valid/path\n"
            "Or pass CMake option: -DMAKESELF_PATH=/valid/path")
    endif()
    if(NOT EXISTS "${MAKESELF_PATH}/makeself-header.sh")
    message(FATAL_ERROR "Script not found at: ${MAKESELF_PATH}/makeself-header.sh\n"
        "Please download the makeself-header.sh file and place it in the same directory as makeself.sh.")
    endif()
    file(MAKE_DIRECTORY ${CMAKE_BINARY_DIR}/makeself)
    configure_file(${MAKESELF_PATH}/makeself.sh
                ${CMAKE_BINARY_DIR}/makeself/makeself.sh
                COPYONLY)
    configure_file(${MAKESELF_PATH}/makeself-header.sh
                ${CMAKE_BINARY_DIR}/makeself/makeself-header.sh
                COPYONLY)
    file(CHMOD ${CMAKE_BINARY_DIR}/makeself/makeself.sh
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
    file(CHMOD ${CMAKE_BINARY_DIR}/makeself/makeself-header.sh
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
    
    set(script_prefix package/opp_math_kernel/hi1980B/scripts)
    install(DIRECTORY ${script_prefix}/
        DESTINATION script
        FILE_PERMISSIONS
                OWNER_READ OWNER_WRITE OWNER_EXECUTE # 文件权限
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
            DIRECTORY_PERMISSIONS
                OWNER_READ OWNER_WRITE OWNER_EXECUTE # 目录权限
                GROUP_READ GROUP_EXECUTE
                WORLD_READ WORLD_EXECUTE
    )
    install(DIRECTORY package/release/scripts/
        DESTINATION script
        FILES_MATCHING
            PATTERN "*"
            PATTERN "user_assets.inc" EXCLUDE
        PATTERN "common_uninstall.sh" EXCLUDE
        PATTERN "common_install.sh" EXCLUDE
        PATTERN "cleanup.sh" EXCLUDE
        PATTERN "install.sh" EXCLUDE
        PATTERN "uninstall.sh" EXCLUDE 
    )
    set(COMMON_FILES
        ${CMAKE_BINARY_DIR}/delivery/${PRODUCT}/install_common_parser.sh
        ${CMAKE_BINARY_DIR}/delivery/${PRODUCT}/common_func_v2.inc
        ${CMAKE_BINARY_DIR}/delivery/${PRODUCT}/common_func_v3.inc
        package/common_install.inc
        package/script_operator.inc
        package/version_cfg.inc
    )

    set(PACKAGES_FILES
        ${COMMON_FILES}
        package/multi_version.inc
        package/opp_math_kernel/opp_math_kernel_custom_create_softlink.sh
        package/opp_math_kernel/opp_math_kernel_custom_remove_softlink.sh
        package/opp_math_kernel/opp_math_kernel_custom_install.sh
        package/opp_math_kernel/opp_math_kernel_custom_uninstall.sh
        package/opp_math_kernel/opp_math_kernel_custom_common.sh
    )
    set(LATEST_MANGER_FILES
        ${COMMON_FILES}
        package/release/scripts/common_func.inc
        package/release/scripts/version_compatiable.inc
        package/release/scripts/check_version_required.awk
    )
    install(FILES ${PACKAGE_FILES}
        DESTINATION script
    )
    install(FILES ${LATEST_MANGER_FILES}
        DESTINATION latest_manager
    )
    install(FILES package/release/config/common/path.cfg
        DESTINATION opp/conf
    )

    install(FILES build/tbe/op_info_cfg/ai_core/ascend910B/aic-ascend910b-ops-info.json
        DESTINATION opp/build-in/op_kernel/config/ascend910b/ops_math
    )

    file(GLOB_RECURSE ACLNN_L2_GEN_HEADERS LIST_DIRECTORIES OFF "${CMAKE_BINARY_DIR}/autogen/aclnn_*.h")
    file(GLOB ACLNN_L2_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/math/**/op_host/op_api/aclnn_*.h")
    message(STATUS "Found ACLNN l2 headers: ${ACLNN_L2_HEADERS}")
    install(FILES ${ACLNN_L2_HEADERS}
        DESTINATION opp/built-in/op_api/include/aclnnop
    )
    install(FILES ${ACLNN_L2_HEADERS}
        DESTINATION opp/built-in/op_api/include/aclnnop/level2
    )

    file(GLOB ACLNN_L0_HEADERS "${CMAKE_CURRENT_SOURCE_DIR}/math/**/op_host/op_api/*.h")
    list(FILTER ACLNN_L0_HEADERS EXCLUDE REGEX "aclnn_.*\\.h")
    message(STATUS "Found ACLNN l0 headers: ${ACLNN_L0_HEADERS}")
    install(FILES ${ACLNN_L0_HEADERS}
        DESTINATION opp/built-in/op_api/include/aclnn_kernels
    )

    install(FILES build/math/libopapi_math.so
        DESTINATION opp/built-in/op_api/lib/${CMAKE_SYSTEM_PROCESSOR}
    )

    install(FILES build/math/libophost_math.so
        DESTINATION opp/built-in/op_host/lib/${CMAKE_SYSTEM_PROCESSOR}
    )

    install(DIRECTORY build/binary/ascend910b/bin/ascend910b/
        DESTINATION opp/built-in/op_kernel/ai_core/bin/ascend910b
    )

    install(DIRECTORY build/binary/ascend910b/bin/config/ascend910b/
        DESTINATION opp/built-in/op_kernel/config/ascend910b
    )

    install(DIRECTORY package/latest_manager/scripts/
        DESTINATION latest_manager
    )

    install(DIRECTORY package/opp/scripts/
        DESTINATION opp_math_kernel/bin
    )

    install(FILES ${CMAKE_BINARY_DIR}/delivery/${PRODUCT}/opp_math_kernel/opp/scene.info
        DESTINATION opp
    )

    set(GENERATE_PROTO_HEADER package/gen_proto.py)
    execute_process(
        COMMAND python3 ${GENERATE_PROTO_HEADER}
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE result
        ERROR_VARIABLE error
        RESULT_VARIABLE code
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )

    install(FILES build/ops_proto_math.h
        DESTINATION opp/built-in/op_graph/include
    )

    set(GENERATE_FILELIST_SCRIPT package/package.py)
    message("CMAKE_SOURCE_DIR ${CMAKE_SOURCE_DIR}")
    set(CSV_OUTPUT ${CMAKE_SOURCE_DIR}/build/delivery/ascend910B/filelist.csv)
    execute_process(
        COMMAND python3 ${GENERATE_FILELIST_SCRIPT} --pkg_name opp_math_kernel --chip_scenes hi1980B --product ascend910B --chip_name Ascend910B --os_arch linux.x86_64
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        OUTPUT_VARIABLE result
        ERROR_VARIABLE error
        RESULT_VARIABLE code
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    message(STATUS "package.py result: ${code}")
    if(NOT code EQUAL 0)
        message(FATAL_ERROR "Filelist generation failed: ${error}")
    else()
        message(STATUS "Filelist generated successfully: ${result}")

        if(NOT EXISTS ${CSV_OUTPUT})
            message(FATAL_ERROR "Output file not created: ${CSV_OUTPUT}")
        endif()
    endif()
    set(OUT_PUT
        ${CMAKE_SOURCE_DIR}/build/delivery/ascend910B/filelist.csv
        ${CMAKE_SOURCE_DIR}/build/delivery/ascend910B/opp_math_kernel/scene.info
        ${CMAKE_SOURCE_DIR}/build/delivery/ascend910B/opp_math_kernel/version.info
    )

    install(FILES
        ${OUT_PUT}
        DESTINATION .
    )

    # ================= CPack =================
    set(CPACK_PACKAGE_NAME "${PROJECT_NAME}")
    set(CPACK_PACKAGE_VERSION "${PROJECT_VERSION}")
    set(CPACK_PACKAGE_VENDOR "My Company")
    set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "My Awesome Application")
    set(CPACK_PACKAGE_HOMEPAGE_URL "https://example.com")

    set(CPACK_PACKAGE_FILE_NAME "${CPACK_PACKAGE_NAME} -${CPACK_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}")
    
    set(CPACK_CMAKE_SOURCE_DIR "${CMAKE_SOURCE_DIR}")
    set(CPACK_CMAKE_BINARY_DIR "${CMAKE_BINARY_DIR}")
    set(CPACK_CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")
    set(CPACK_CMAKE_CURRENT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

    set(CPACK_GENERATOR External)
    set(CPACK_EXTERNAL_PACKAGE_SCRIPT "${CMAKE_SOURCE_DIR}/makeself.cmake")
    set(CPACK_EXTERNAL_ENABLE_STAGING true)

    message(STATUS "${CPACK_PACKAGE_NAME} ${CPACK_PACKAGE_VERSION} ${CPACK_PACKAGE_FILE_NAME} ${CPACK_CMAKE_SOURCE_DIR}
            ${CMAKE_INSTALL_PREFIX} ${CPACK_CMAKE_INSTALL_PREFIX} ${CPACK_CMAKE_CURRENT_SOURCE_DIR} ${CPACK_GENERATOR} ${CPack}")
    include(CPack)

endfunction()