cmake_minimum_required(VERSION 3.14)
project(ACLNN_ADAM_APPLY_ONE)

add_compile_options(-std=c++11)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")

set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

add_executable(test_aclnn_adam_apply_one test_aclnn_adam_apply_one.cpp)

if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

set(VENDORS_DIR "${ASCEND_PATH}/opp/vendors")
file(GLOB CUSTOM_DIRS "${VENDORS_DIR}/*")
foreach(CUSTOM_DIR ${CUSTOM_DIRS})
    if(IS_DIRECTORY ${CUSTOM_DIR})
        set(TARGET_SUBDIR ${CUSTOM_DIR})
    endif()
endforeach()

if(NOT DEFINED TARGET_SUBDIR)
    message(FATAL_ERROR "Cannot find custom op package in ${ASCEND_PATH}")
endif()

set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${TARGET_SUBDIR}/op_api/include
)
include_directories(
    ${INCLUDE_BASE_DIR}
)

target_link_libraries(test_aclnn_adam_apply_one PRIVATE
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so
)
target_link_options(test_aclnn_adam_apply_one PRIVATE
    "-Wl,-rpath,${TARGET_SUBDIR}/op_api/lib"
)

install(TARGETS test_aclnn_adam_apply_one DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
