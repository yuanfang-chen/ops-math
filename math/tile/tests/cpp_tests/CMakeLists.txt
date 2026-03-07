cmake_minimum_required(VERSION 3.16)
project(tile_op LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_INSTALL_PATH})
    set(ASCEND_INSTALL_PATH "/usr/local/Ascend/ascend-toolkit/latest")
else()
    set(ASCEND_INSTALL_PATH $ENV{ASCEND_INSTALL_PATH})
endif()
message(STATUS "ASCEND_INSTALL_PATH: ${ASCEND_INSTALL_PATH}")

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend910b2" CACHE STRING "SoC version")
endif()
message(STATUS "SOC_VERSION: ${SOC_VERSION}")

set(ASCEND_CANN_PACKAGE_PATH ${ASCEND_INSTALL_PATH})
set(ASCEND_INC_PATH ${ASCEND_INSTALL_PATH}/include)
set(ASCEND_LIB_PATH ${ASCEND_INSTALL_PATH}/lib64)

include(ExternalProject)
include(${ASCEND_INSTALL_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)

ascendc_library(tile_kernels SHARED op_kernel/tile.cpp)

add_executable(test_tile src/tile_host.cpp)

target_include_directories(test_tile PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_INC_PATH}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${ASCEND_INSTALL_PATH}/compiler/tikcpp/tikcfw
    ${ASCEND_INSTALL_PATH}/compiler/tikcpp/tikcfw/impl
)

target_link_directories(test_tile PRIVATE
    ${ASCEND_LIB_PATH}
    ${CMAKE_CURRENT_BINARY_DIR}
    /usr/local/Ascend/driver/lib64/driver
)

target_link_libraries(test_tile PRIVATE
    ascendcl
    runtime
    ascend_hal
    tile_kernels
)

add_dependencies(test_tile tile_kernels)

add_executable(test_dtype src/test_dtype.cpp)
target_include_directories(test_dtype PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_INC_PATH}
    ${CMAKE_CURRENT_BINARY_DIR}
    ${ASCEND_INSTALL_PATH}/compiler/tikcpp/tikcfw
    ${ASCEND_INSTALL_PATH}/compiler/tikcpp/tikcfw/impl
)
target_link_directories(test_dtype PRIVATE
    ${ASCEND_LIB_PATH}
    ${CMAKE_CURRENT_BINARY_DIR}
    /usr/local/Ascend/driver/lib64/driver
)
target_link_libraries(test_dtype PRIVATE ascendcl runtime ascend_hal tile_kernels)
add_dependencies(test_dtype tile_kernels)
