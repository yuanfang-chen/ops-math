cmake_minimum_required(VERSION 3.14)
project(stateless_random_uniform_v3)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(ASCENDC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../../../asc-devkit)

set(OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/op_host/op_api)

include_directories(
    ${ASCENDC_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch35
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/arch35
)

set(OP_HOST_SOURCES
    op_host/stateless_random_uniform_v3_def.cpp
    op_host/stateless_random_uniform_v3_infershape.cpp
    op_host/arch35/stateless_random_uniform_v3_tiling_arch35.cpp
    op_host/op_api/stateless_random_uniform_v3.cpp
)

set(OP_KERNEL_SOURCES
    op_kernel/stateless_random_uniform_v3.cpp
    op_kernel/arch35/stateless_random_uniform_v3_impl.h
    op_kernel/arch35/stateless_random_uniform_v3.h
)

set(OP_GRAPH_SOURCES
    op_graph/stateless_random_uniform_v3_graph_infer.cpp
)

add_library(op_host_stateless_random_uniform_v3 STATIC ${OP_HOST_SOURCES})
add_library(op_kernel_stateless_random_uniform_v3 STATIC ${OP_KERNEL_SOURCES})
add_library(op_graph_stateless_random_uniform_v3 STATIC ${OP_GRAPH_SOURCES})
