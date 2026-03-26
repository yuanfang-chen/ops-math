# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "ascend310p" "ascend910_93" "ascend910b" "ascend950" "mc62cm12a")
# 设置每种芯片类型对应的tiling文件目录，即采用op_host目录下哪个文件夹下的tiling文件编译
set(SUPPORT_TILING_DIR "arch32" "arch32" "arch32" "arch35" "arch35")

add_all_modules_sources(OPTYPE split_v ACLNNTYPE aclnn COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP FALSE)

# NOTE:
# add_all_modules_sources() only auto-collects tiling sources matching
# op_host/*_tiling*.cpp and op_host/<arch>/*_tiling*.cpp.
# split_v strategy sources are named split_v_strategy_*.cpp, so we add them
# explicitly to the tiling object target.
# set(SPLIT_V_ARCH32_STRATEGY_SRCS
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_common.cpp
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_dispatch.cpp
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_mode1.cpp
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_mode2.cpp
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_mode3.cpp
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_mode4.cpp
#     ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch32/split_v_strategy_mode5.cpp
# )

# if(TARGET ${OPHOST_NAME}_tiling_obj)
#     target_sources(${OPHOST_NAME}_tiling_obj PRIVATE ${SPLIT_V_ARCH32_STRATEGY_SRCS})
# endif()
