cmake_minimum_required(VERSION 3.16.0)

project(reduce_log_sum_exp_tests NONE)

message(STATUS "ReduceLogSumExp tests 使用脚本驱动，入口位于 tests/st 和 tests/ut。")

add_custom_target(reduce_log_sum_exp_msopst_host
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/st/run_msopst_host.sh render
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Render ReduceLogSumExp msopst host case"
)

add_custom_target(reduce_log_sum_exp_kernel_ut
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/ut/op_kernel/generate_kernel_ut.sh generate
    WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    COMMENT "Generate ReduceLogSumExp kernel UT scaffold"
)
