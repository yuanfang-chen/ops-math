cmake_minimum_required(VERSION 3.16)
project(test_aclnn_is_finite_asan LANGUAGES CXX)

option(ENABLE_ASAN "Enable AddressSanitizer" ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CANN_PATH "" CACHE PATH "Path to Ascend toolkit (contains include/ and lib64/)")
if(NOT CANN_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH} AND EXISTS "$ENV{ASCEND_HOME_PATH}")
        set(CANN_PATH "$ENV{ASCEND_HOME_PATH}")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(CANN_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    else()
        message(FATAL_ERROR "CANN_PATH is not set. Please pass -DCANN_PATH=<ascend toolkit path>.")
    endif()
endif()

add_executable(test_aclnn_is_finite test_aclnn_is_finite.cpp)

target_include_directories(test_aclnn_is_finite PRIVATE
        "${CANN_PATH}/include"
        "${CANN_PATH}/include/aclnnop"
        "${CANN_PATH}/include/aclnnop/level2"
        "${CMAKE_CURRENT_SOURCE_DIR}/../op_api"
)

target_link_directories(test_aclnn_is_finite PRIVATE
        "${CANN_PATH}/lib64"
        "${CANN_PATH}/lib64/stub"
)

target_link_directories(test_aclnn_is_finite PRIVATE
        "/home/zhouqilong/Ascend/cann-9.0.0/x86_64-linux/lib64"
        "/home/zhouqilong/code/ops-math/build"
)

target_link_libraries(test_aclnn_is_finite PRIVATE
        ascendcl
        opapi_math
        nnopbase
)

set_target_properties(test_aclnn_is_finite PROPERTIES
        BUILD_RPATH "${CANN_PATH}/lib64;${CANN_PATH}/lib64/stub"
)

if(ENABLE_ASAN)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(test_aclnn_is_finite PRIVATE -fsanitize=address -fno-omit-frame-pointer -g -O1)
        target_link_options(test_aclnn_is_finite PRIVATE -fsanitize=address)
    else()
        message(WARNING "ASan is only configured for GCC/Clang toolchains.")
    endif()
endif()
