# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 架构检测
if (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
    message(STATUS "Detected architecture: x86_64")
    set(ARCH x86_64)
elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|arm")
    message(STATUS "Detected architecture: ARM64")
    set(ARCH aarch64)
else ()
    message(WARNING "Unknown architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif ()

# 设置计算单元
if (NOT ASCEND_COMPUTE_UNIT)
    set(ASCEND_COMPUTE_UNIT "ascend910b")
    message(STATUS "Using default compute unit: ${ASCEND_COMPUTE_UNIT}")
else ()
    message(STATUS "Using compute units: ${ASCEND_COMPUTE_UNIT}")
endif ()

# 生成资源文件的函数
function(generate_static_resources compute_unit)
    set(RESOURCE_PATH ${CMAKE_BINARY_DIR}/autogen/${compute_unit}/aclnnop_resource)

    # 清理旧资源
    file(REMOVE_RECURSE ${RESOURCE_PATH})
    file(MAKE_DIRECTORY ${RESOURCE_PATH})

    # 生成静态操作资源INI文件
    execute_process(
            COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/build_opp_kernel_static.py
            GenStaticOpResourceIni -s ${compute_unit} -b ${CMAKE_BINARY_DIR}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            RESULT_VARIABLE result
    )
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "Failed to generate static op resource INI for ${compute_unit}")
    endif ()

    # 静态编译生成代码
    execute_process(
            COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/build_opp_kernel_static.py
            StaticCompile -s ${compute_unit} -b ${CMAKE_BINARY_DIR} -n=0 -a=${ARCH}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            RESULT_VARIABLE result
    )
    if (NOT result EQUAL 0)
        message(FATAL_ERROR "Failed to static compile for ${compute_unit}")
    endif ()

    message(STATUS "Generated static resources for ${compute_unit}")
endfunction()

# 主静态库目标
if (TARGET ${OPHOST_NAME}_infer_obj OR TARGET ${OPHOST_NAME}_tiling_obj OR TARGET ${OPHOST_NAME}_aicpu_objs)
    add_library(
            ${OPHOST_NAME}_static STATIC
            $<$<TARGET_EXISTS:${OPHOST_NAME}_infer_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_infer_obj>>
            $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>>
            $<$<TARGET_EXISTS:${OPHOST_NAME}_aicpu_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_aicpu_objs>>
            $<$<TARGET_EXISTS:${COMMON_NAME}_obj>:$<TARGET_OBJECTS:${COMMON_NAME}_obj>>
    )

    # 符号生成作为后构建步骤
    add_custom_command(TARGET ${OPHOST_NAME}_static
            POST_BUILD
            COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/build_opp_kernel_static.py
            GenerateSymbol -l ${CMAKE_BINARY_DIR}/lib${OPHOST_NAME}_static.a
            -s ${CMAKE_BINARY_DIR}/${OPHOST_NAME}.txt
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin_tmp
            COMMENT "Generating symbols for ${OPHOST_NAME}_static")

    target_link_libraries(
            ${OPHOST_NAME}_static
            PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>
            c_sec
            -Wl,--no-as-needed
            register
            $<$<BOOL:${BUILD_WITH_INSTALLED_DEPENDENCY_CANN_PKG}>:$<BUILD_INTERFACE:optiling>>
            $<$<TARGET_EXISTS:opsbase>:opsbase>
            -Wl,--as-needed
            -Wl,--whole-archive
            rt2_registry_static
            tiling_api
            -Wl,--no-whole-archive
    )
endif ()

# OPAPI静态库目标
if (TARGET ${OPHOST_NAME}_opapi_obj OR TARGET opbuild_gen_aclnn_all)
    if (TARGET ${OPHOST_NAME}_opapi_obj)
        target_compile_definitions(${OPHOST_NAME}_opapi_obj PUBLIC ACLNN_WITH_BINARY)
    endif ()
    if (TARGET opbuild_gen_aclnn_all)
        target_compile_definitions(opbuild_gen_aclnn_all PUBLIC ACLNN_WITH_BINARY)
    endif ()

    add_library(
            ${OPAPI_NAME}_static STATIC
            $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_obj>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_obj>>
            $<$<TARGET_EXISTS:opbuild_gen_aclnn_all>:$<TARGET_OBJECTS:opbuild_gen_aclnn_all>>
    )

    # 符号生成作为后构建步骤
    add_custom_command(TARGET ${OPAPI_NAME}_static
            POST_BUILD
            COMMAND python3 ${PROJECT_SOURCE_DIR}/scripts/util/build_opp_kernel_static.py
            GenerateSymbol -l ${CMAKE_BINARY_DIR}/lib${OPAPI_NAME}_static.a
            -s ${CMAKE_BINARY_DIR}/${OPAPI_NAME}.txt
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin_tmp
            COMMENT "Generating symbols for ${OPAPI_NAME}_static")
endif ()

# 为每个计算单元创建资源库
foreach (compute_unit ${ASCEND_COMPUTE_UNIT})
    # 在配置时生成资源
    generate_static_resources(${compute_unit})

    set(RESOURCE_PATH ${CMAKE_BINARY_DIR}/autogen/${compute_unit}/aclnnop_resource)
    file(GLOB RESOURCE_CPP ${RESOURCE_PATH}/*.cpp)

    if (RESOURCE_CPP)
        add_library(resource_${compute_unit}_static STATIC ${RESOURCE_CPP})
        target_include_directories(resource_${compute_unit}_static PRIVATE ${OPAPI_INCLUDE})

        set_target_properties(resource_${compute_unit}_static PROPERTIES
                ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit}
                OUTPUT_NAME resource_static)
    endif ()
endforeach ()

# 最终静态库合并目标
add_custom_target(${OPSTATIC_NAME} ALL)

# 添加依赖关系
if (TARGET ${OPHOST_NAME}_static)
    add_dependencies(${OPSTATIC_NAME} ${OPHOST_NAME}_static)
endif ()

if (TARGET ${OPAPI_NAME}_static)
    add_dependencies(${OPSTATIC_NAME} ${OPAPI_NAME}_static)
endif ()

foreach (compute_unit ${ASCEND_COMPUTE_UNIT})
    if (TARGET resource_${compute_unit}_static)
        add_dependencies(${OPSTATIC_NAME} resource_${compute_unit}_static)
    endif ()
endforeach ()

# 库合并的自定义命令
foreach (compute_unit ${ASCEND_COMPUTE_UNIT})
    if (TARGET resource_${compute_unit}_static)
        add_custom_command(TARGET ${OPSTATIC_NAME}
                PRE_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit}
                COMMAND cd ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit} && ${CMAKE_AR} x ${CMAKE_BINARY_DIR}/lib${OPHOST_NAME}_static.a
                COMMAND cd ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit} && ${CMAKE_AR} x libresource_static.a
                COMMAND cd ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit} && ${CMAKE_AR} x ${CMAKE_BINARY_DIR}/lib${OPAPI_NAME}_static.a
                COMMAND cd ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit} && ${CMAKE_AR} qcs lib${OPSTATIC_NAME}.a *.o
                COMMAND cd ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit} && rm -f *.o
                WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
                COMMENT "Merging static libraries for ${compute_unit}")

        if (ENABLE_PACKAGE)
            install(FILES ${CMAKE_BINARY_DIR}/bin_tmp/${compute_unit}/lib${OPSTATIC_NAME}.a
                    DESTINATION ${STATIC_BIN_INSTALL_DIR}
                    OPTIONAL)
        endif ()
    endif ()
endforeach ()