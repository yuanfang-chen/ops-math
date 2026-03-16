cmake_minimum_required(VERSION 3.14)

# 设置工程名
project(ACLNN_RSQRT_GRAD)

# 设置C++编译标准
add_compile_options(-std=c++11)

# 设置编译输出目录为当前目录下的bin文件夹
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")    

# 设置调试和发布模式的编译选项
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 添加可执行文件，指定算子调用的 cpp 文件
add_executable(test_aclnn_rsqrt_grad test_aclnn_rsqrt_grad.cpp)         

# 自动获取或设置 CANN 软件包目录 (根据你之前的日志，默认修改为你环境的实际路径)
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")      
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/home/developer/Ascend/cann-8.5.0")
endif()

# 获取自定义算子包名称
set(VENDORS_DIR "${ASCEND_PATH}/opp/vendors")
file(GLOB CUSTOM_DIRS "${VENDORS_DIR}/*")
foreach(CUSTOM_DIR ${CUSTOM_DIRS})
    if(IS_DIRECTORY ${CUSTOM_DIR})
        set(TARGET_SUBDIR ${CUSTOM_DIR})
    endif()
endforeach()

if(NOT DEFINED TARGET_SUBDIR)
    message(FATAL_ERROR "在路径 ${VENDORS_DIR} 中未找到自定义算子包，请确认是否已执行 --pkg 编译部署！") 
endif()

# 设置头文件路径
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${TARGET_SUBDIR}/op_api/include    # 自定义算子需要的头文件
)

# 链接所需的动态库
target_link_libraries(test_aclnn_rsqrt_grad PRIVATE             
    ${ASCEND_PATH}/lib64/libascendcl.so
    ${ASCEND_PATH}/lib64/libnnopbase.so
    ${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so   # 自定义算子的 opapi 库
)

target_link_options(test_aclnn_rsqrt_grad PRIVATE
    "-Wl,-rpath,${TARGET_SUBDIR}/op_api/lib" 
)

# 安装目标文件到bin目录  
install(TARGETS test_aclnn_rsqrt_grad DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})