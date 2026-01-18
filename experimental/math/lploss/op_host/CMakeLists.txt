cmake_minimum_required(VERSION 3.14)

file(GLOB SRC_FILES *.cpp)

# -----------------------------------------------------------------------------
# 1. 定义算子原型库 (用于 GE 图引擎)
# -----------------------------------------------------------------------------
add_library(cust_op_proto SHARED ${SRC_FILES})

target_compile_options(cust_op_proto PRIVATE
    -D_FORTIFY_SOURCE=2
    -O2
    -std=c++11
)

target_link_libraries(cust_op_proto PRIVATE
    intf_pub
    exe_graph
    register
    tiling_api
)

# -----------------------------------------------------------------------------
# 2. [核心修复] 定义 Tiling 库 (用于 Kernel 编译依赖)
#    注意：必须命名为 cust_optiling
# -----------------------------------------------------------------------------
add_library(cust_optiling SHARED ${SRC_FILES})

target_compile_options(cust_optiling PRIVATE
    -D_FORTIFY_SOURCE=2
    -O2
    -std=c++11
)

target_link_libraries(cust_optiling PRIVATE
    intf_pub
    exe_graph
    register
    tiling_api
)

# 安装规则（可选，避免安装报错）
install(TARGETS cust_op_proto cust_optiling
    LIBRARY DESTINATION packages/vendors/${vendor_name}/op_impl/cpu/aicpu/lib
    OPTIONAL
)