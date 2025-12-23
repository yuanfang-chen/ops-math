/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pad_v3.cpp
 * \brief pad_v3 kernel
 */
#include "./arch35/pad_constant.h"
#include "./arch35/pad_edge.h"

using namespace PadV3;

#define CONSTANT_SLICE_BRANCH 10000
#define CONSTANT_SIMT_BRANCH 20000
#define CONSTANT_SIMT_BIG_SIZE_BRANCH 20001
#define CONSTANT_CUT_LAST_DIM_BRANCH 30010
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM2 30021
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM3 30031
#define CONSTANT_BIG_LAST_DIM_BRANCH_DIM4 30041
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM2 30022
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM3 30032
#define CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM4 30042
#define CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM2 30023
#define CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM3 30033
#define CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM4 30043

#define EDGE_SIMT_BRANCH 23000
#define EDGE_SIMT_BIG_SIZE_BRANCH 23001
#define EDGE_CUT_LAST_DIM_BRANCH 33010
#define EDGE_BIG_LAST_DIM_BRANCH_DIM2 33021
#define EDGE_BIG_LAST_DIM_BRANCH_DIM3 33031
#define EDGE_BIG_LAST_DIM_BRANCH_DIM4 33041
#define EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM2 33022
#define EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM3 33032
#define EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM4 33042

extern "C" __global__ __aicore__ void pad_v3(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR constValues, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (TILING_KEY_IS(CONSTANT_CUT_LAST_DIM_BRANCH)) { // 30000
        PadV3::LaunchKernelPadWithHugeWidth<DTYPE_X>(x, paddings, y, tiling, constValues);
    } else if (TILING_KEY_IS(CONSTANT_BIG_LAST_DIM_BRANCH_DIM2)) { // 30021
        PadV3::LaunchKernelPadWithNormalWidth<DTYPE_X, CONSTANT_BIG_LAST_DIM_BRANCH_DIM2>(
            x, paddings, y, tiling, constValues);
    } else if (TILING_KEY_IS(CONSTANT_BIG_LAST_DIM_BRANCH_DIM3)) { // 30031
        PadV3::LaunchKernelPadWithNormalWidth<DTYPE_X, CONSTANT_BIG_LAST_DIM_BRANCH_DIM3>(
            x, paddings, y, tiling, constValues);
    } else if (TILING_KEY_IS(CONSTANT_BIG_LAST_DIM_BRANCH_DIM4)) { // 30041
        PadV3::LaunchKernelPadWithNormalWidth<DTYPE_X, CONSTANT_BIG_LAST_DIM_BRANCH_DIM4>(
            x, paddings, y, tiling, constValues);
    } else if (
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM2) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM3) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_GATHER_BRANCH_DIM4)) { // 30002
        PadV3::LaunchKernelPadGather<DTYPE_X>(x, paddings, y, tiling, constValues);
    } else if (
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM2) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM3) ||
        TILING_KEY_IS(CONSTANT_SMALL_LAST_DIM_SCATTER_BRANCH_DIM4)) { // 30002
        PadV3::LaunchKernelPadScatter<DTYPE_X>(x, paddings, y, tiling, constValues);
    } else if (TILING_KEY_IS(CONSTANT_SIMT_BRANCH)) { // 20000
        PadV3::LaunchKernelPadSimt<DTYPE_X>(x, paddings, y, tiling, constValues);
    } else if (TILING_KEY_IS(CONSTANT_SIMT_BIG_SIZE_BRANCH)) { // 20001
        PadV3::LaunchKernelPadSimtHuge<DTYPE_X>(x, paddings, y, tiling, constValues);
    }

    else if (TILING_KEY_IS(EDGE_SIMT_BRANCH)) { // 23000
        PadV3::LaunchKernelPadEdgeSimt<DTYPE_X>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_SIMT_BIG_SIZE_BRANCH)) { // 23001
        PadV3::LaunchKernelPadEdgeSimtHuge<DTYPE_X>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_CUT_LAST_DIM_BRANCH)) { // 33010
        PadV3::LaunchKernelPadEdgeWithHugeWidth<DTYPE_X>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_BIG_LAST_DIM_BRANCH_DIM2)) { // 33021
        PadV3::LaunchKernelPadEdgeWithNormalWidth<DTYPE_X, EDGE_BIG_LAST_DIM_BRANCH_DIM2>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_BIG_LAST_DIM_BRANCH_DIM3)) { // 33031
        PadV3::LaunchKernelPadEdgeWithNormalWidth<DTYPE_X, EDGE_BIG_LAST_DIM_BRANCH_DIM3>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_BIG_LAST_DIM_BRANCH_DIM4)) { // 33041
        PadV3::LaunchKernelPadEdgeWithNormalWidth<DTYPE_X, EDGE_BIG_LAST_DIM_BRANCH_DIM4>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM2)) { // 33022
        PadV3::LaunchKernelPadEdgeGather<DTYPE_X, EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM2>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM3)) { // 33032
        PadV3::LaunchKernelPadEdgeGather<DTYPE_X, EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM3>(x, paddings, y, tiling);
    } else if (TILING_KEY_IS(EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM4)) { // 33042
        PadV3::LaunchKernelPadEdgeGather<DTYPE_X, EDGE_SMALL_LAST_DIM_GATHER_BRANCH_DIM4>(x, paddings, y, tiling);
    }
}