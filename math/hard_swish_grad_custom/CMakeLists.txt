cmake_minimum_required(VERSION 3.16.0)
project(hard_swish_grad_custom_op_prj)
find_package(ASC REQUIRED)

# =============================================================================
# Architecture configuration
#
# arch32 (Ascend910B): DAV_2002
#   - Uses hard_swish_grad_custom_arch32.cpp
# =============================================================================

# Arch32 chips only
set(ARCH32_COMPUTE_UNITS
    ascend910b
)

# If user did not specify, compile for all supported chips
if(NOT DEFINED ASCEND_COMPUTE_UNIT OR ASCEND_COMPUTE_UNIT STREQUAL "")
    set(ASCEND_COMPUTE_UNIT ${ARCH32_COMPUTE_UNITS})
endif()
set(package_name hard_swish_grad_custom)

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_host")
    add_subdirectory(op_host)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel")
    add_subdirectory(op_kernel)
endif()
