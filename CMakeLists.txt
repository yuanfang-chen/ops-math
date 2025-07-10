cmake_minimum_required(VERSION 3.14)
set(PKG_NAME math)
project(${PKG_NAME})

set(COMMON_NAME common_${PKG_NAME})
set(OPHOST_NAME ophost_${PKG_NAME})
set(GRAPH_PLUGIN_NAME graph_plugin_${PKG_NAME})
#set(CMAKE_CXX_STANDARD 14)

if(UNIX)
    include(cmake/intf_pub_linux.cmake)
    if(ENABLE_TEST)
        include(cmake/intf_pub_llt_gccnative.cmake)
    endif()
else()
    message(FATAL_ERROR "System not supported.")
endif()

add_compile_options(-Werror=format -Wformat-signedness -Werror=bool-compare -fno-common -fno-strict-aliasing)

if(DEFINED ENV{ASCEND_CUSTOM_PATH})
    set(ASCEND_DIR $ENV{ASCEND_CUSTOM_PATH})
else()
    set(ASCEND_DIR /usr/local/Ascend/latest)
endif()
message("Search libs under install path ${ASCEND_DIR}")

set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/)

set(CMAKE_MODULE_PATH
        ${CMAKE_MODULE_PATH}
        ${CMAKE_CURRENT_SOURCE_DIR}/cmake/modules
        )

find_package(alog MODULE REQUIRED)
#find_package(json MODULE REQUIRED)
link_libraries(alog_headers)

include_directories(${ASCEND_DIR}/include
        ${ASCEND_DIR}/include/aclnnop
        ${ASCEND_DIR}/include/aclnn
        # aclnn start
        ${ASCEND_DIR}/include/experiment  # fixme
        ${ASCEND_DIR}/include/experiment/platform  # fixme
        ${ASCEND_DIR}/include/experiment/runtime  # fixme
        ${ASCEND_DIR}/include/experiment/msprof  # fixme
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef  # fixme
        ${ASCEND_DIR}/opensdk/opensdk/include/runtime/runtime  # fixme
        # aclnn end
        # infer start
        ${ASCEND_DIR}/include/exe_graph
        ${ASCEND_DIR}/opensdk/opensdk/json/include # fixme
        # infer end
        # tiling start
        ${ASCEND_DIR}/opensdk/opensdk/include/metadef/external # fixme
        ${ASCEND_DIR}/include/tiling
        # tiling end
        ${alog_INCLUDE_DIRS}
        common/include/opapi
        common/include/op_common
        common/include/op_common/log
        )

link_directories(${ASCEND_DIR}/lib64)


# 获取当前目录下的所有子目录
file(GLOB SUBDIRECTORIES LIST_DIRECTORIES true RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)

# 遍历子目录
foreach(SUBDIR ${SUBDIRECTORIES})
    # 检查子目录中是否存在 CMakeLists.txt
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${SUBDIR}/CMakeLists.txt)
        message(STATUS "Found CMakeLists.txt in subdirectory: ${SUBDIR}")
        add_subdirectory(${SUBDIR})
    endif()
endforeach()

if(TARGET ${COMMON_NAME}_objs)
    target_link_libraries(${COMMON_NAME}_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>)
    add_library(${COMMON_NAME} SHARED
            $<$<BOOL:$<TARGET_OBJECTS:${COMMON_NAME}_objs>>:$<TARGET_OBJECTS:${COMMON_NAME}_objs>>
            )
    target_link_libraries(${COMMON_NAME} PRIVATE
            c_sec
            -Wl,--no-as-needed
            register
            -Wl,--as-needed
            exe_graph
            -Wl,--whole-archive
            tiling_api
            -Wl,--no-whole-archive
            )
endif()

if(TARGET ${OPHOST_NAME}_infershape_objs)
    target_link_libraries(${OPHOST_NAME}_infershape_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>)
endif()

if(TARGET ${OPHOST_NAME}_infer_objs)
    target_compile_options(${OPHOST_NAME}_infer_objs PRIVATE -std=c++14)
    target_link_libraries(${OPHOST_NAME}_infer_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>)
endif()

if(TARGET ${OPHOST_NAME}_opapi_objs)
    target_compile_options(${OPHOST_NAME}_opapi_objs PRIVATE -std=c++17)
    target_link_libraries(${OPHOST_NAME}_opapi_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>)
endif()

if(TARGET ${OPHOST_NAME}_tiling_objs)
    target_compile_definitions(${OPHOST_NAME}_tiling_objs PRIVATE
            OPS_UTILS_LOG_SUB_MOD_NAME="OP_TILING"
            )
    target_link_libraries(${OPHOST_NAME}_tiling_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx14>)
endif()

if(TARGET ${OPHOST_NAME}_opdef_objs)
    target_link_libraries(${OPHOST_NAME}_opdef_objs PRIVATE $<BUILD_INTERFACE:intf_pub_cxx17>)
endif()


add_library(${OPHOST_NAME} SHARED
        $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_infer_objs>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_infer_objs>>
        $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_pass_objs>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_pass_objs>>
        $<$<TARGET_EXISTS:${GRAPH_PLUGIN_NAME}_fallback_objs>:$<TARGET_OBJECTS:${GRAPH_PLUGIN_NAME}_fallback_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_infershape_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_infershape_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_tiling_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_tiling_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_opapi_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_opapi_objs>>
        $<$<TARGET_EXISTS:${OPHOST_NAME}_opdef_objs>:$<TARGET_OBJECTS:${OPHOST_NAME}_opdef_objs>>
        )

target_link_libraries(${OPHOST_NAME} PRIVATE
        c_sec
        -Wl,--no-as-needed
        register
        -Wl,--as-needed
        exe_graph
        -Wl,--whole-archive
        tiling_api
        -Wl,--no-whole-archive
        nnopbase
        $<$<TARGET_EXISTS:${COMMON_NAME}_objs>:${COMMON_NAME}>
        )
