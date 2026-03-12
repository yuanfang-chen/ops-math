# CMakeLists.txt for my_apply_adam_w_v2 operator tests
# 测试类型: UT + ST

cmake_minimum_required(VERSION 3.16)

# ============================================================================
# 基础配置
# ============================================================================

set(OP_TYPE "my_apply_adam_w_v2")

# ============================================================================
# UT 测试配置
# ============================================================================

# UT 测试源文件
set(UT_SOURCES
    ut/op_host/${OP_TYPE}_tiling_ut.cpp
    ut/op_host/${OP_TYPE}_def_ut.cpp
    ut/op_api/${OP_TYPE}_api_ut.cpp
)

# 创建 UT 测试可执行文件
foreach(ut_source ${UT_SOURCES})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${ut_source}")
        get_filename_component(ut_name ${ut_source} NAME_WE)
        add_executable(${ut_name} ${ut_source})
        
        # 链接库
        target_link_libraries(${ut_name}
            ${OP_TYPE}
            gtest
            gtest_main
        )
        
        # 添加测试
        add_test(NAME ${ut_name} COMMAND ${ut_name})
    endif()
endforeach()

# ============================================================================
# ST 测试配置
# ============================================================================

# ST 测试源文件（Phase 1 暂不构建，Phase 2 添加）
set(ST_SOURCES
    st/${OP_TYPE}_st.cpp
)

# ST 测试可执行文件（Phase 2 后启用）
option(BUILD_ST_TESTS "Build ST tests" OFF)
if(BUILD_ST_TESTS)
    foreach(st_source ${ST_SOURCES})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${st_source}")
            get_filename_component(st_name ${st_source} NAME_WE)
            add_executable(${st_name} ${st_source})
            
            # 链接库
            target_link_libraries(${st_name}
                ${OP_TYPE}
                ascendcl
                acl_op_compiler
            )
            
            # 添加测试
            add_test(NAME ${st_name} COMMAND ${st_name})
        endif()
    endforeach()
endif()

# ============================================================================
# 测试覆盖率配置
# ============================================================================

option(ENABLE_COVERAGE "Enable code coverage" OFF)
if(ENABLE_COVERAGE)
    add_compile_options(--coverage -fprofile-arcs -ftest-coverage)
    link_libraries(--coverage)
endif()

# ============================================================================
# 信息输出
# ============================================================================

message(STATUS "Tests configured for ${OP_TYPE}")
message(STATUS "UT tests: ${UT_SOURCES}")
if(BUILD_ST_TESTS)
    message(STATUS "ST tests: ${ST_SOURCES}")
endif()
