# CMakeLists.txt for atanh ST test
cmake_minimum_required(VERSION 3.10)
project(aclnn_atanh_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use mock aclnn for testing without real operator" OFF)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

if(NOT USE_MOCK)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH environment variable is not set!")
    endif()

    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
    set(ASCENDCL_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(ASCENDCL_LIBRARIES ${CANN_ROOT}/lib64/libascendcl.so)
    set(CANN_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(CANN_LIBRARIES ${CANN_ROOT}/lib64/libopapi.so)
endif()

add_executable(test_aclnn_atanh test_aclnn_atanh.cpp)

if(NOT USE_MOCK)
    find_path(CUSTOM_OP_INCLUDE_DIR
        NAMES aclnn_atanh.h
        PATHS
            ${CANN_ROOT}/opp/vendors/atanh_custom/op_api/include
            /usr/local/Ascend/opp/vendors/atanh_custom/op_api/include
    )

    if(CUSTOM_OP_INCLUDE_DIR)
        message(STATUS "Found custom operator include dir: ${CUSTOM_OP_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "Custom operator include directory not found.")
    endif()

    target_include_directories(test_aclnn_atanh PRIVATE
        ${ASCENDCL_INCLUDE_DIRS}
        ${CANN_INCLUDE_DIRS}
        ${CUSTOM_OP_INCLUDE_DIR}
    )

    find_library(CUSTOM_OP_LIBRARY cust_opapi
        PATHS
            ${CANN_ROOT}/opp/vendors/atanh_custom/op_api/lib
            /usr/local/Ascend/opp/vendors/atanh_custom/op_api/lib
    )

    target_link_libraries(test_aclnn_atanh
        ${ASCENDCL_LIBRARIES}
        ${CANN_LIBRARIES}
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CUSTOM_OP_LIBRARY}
    )
endif()

install(TARGETS test_aclnn_atanh DESTINATION bin)
