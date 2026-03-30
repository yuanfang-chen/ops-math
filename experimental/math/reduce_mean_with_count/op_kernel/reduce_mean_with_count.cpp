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
 * \file reduce_mean_with_count.cpp
 * \brief reduce_mean_with_count算子入口
 */

#include "reduce_mean_with_count.h"


template <typename D_T_X, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__global__ __aicore__ void reduce_mean_with_count(GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReduceMeanWithCountTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceMeanWithCountTilingData, tilingData, tiling);
    if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_0) {
        if constexpr(std::is_same<D_T_X, float>::value) {
            NsReduceMeanWithCount::ReduceMeanWithCount<float, float, METHOD, SMALL_BLOCK_WIDTH, SMALL_REDUCE_METHOD> op;
            op.Init(x, count, count_sum, y, workspace, &tilingData);
            op.ProcessA();
        } else if constexpr(std::is_same<D_T_X, half>::value) {
            NsReduceMeanWithCount::ReduceMeanWithCount<half, float, METHOD, SMALL_BLOCK_WIDTH, SMALL_REDUCE_METHOD> op;
            op.Init(x, count, count_sum, y, workspace, &tilingData);
            op.ProcessA();
        } else if constexpr(std::is_same<D_T_X, bfloat16_t>::value) {
            NsReduceMeanWithCount::ReduceMeanWithCount<bfloat16_t, float, METHOD, SMALL_BLOCK_WIDTH, SMALL_REDUCE_METHOD> op;
            op.Init(x, count, count_sum, y, workspace, &tilingData);
            op.ProcessA();
        }
    } else if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_1) {
        if constexpr(std::is_same<D_T_X, float>::value) {
            NsReduceMeanWithCount::ReduceMeanWithCount<float, float, METHOD, SMALL_BLOCK_WIDTH, SMALL_REDUCE_METHOD> op;
            op.Init(x, count, count_sum, y, workspace, &tilingData);
            op.ProcessB();
        } else if constexpr(std::is_same<D_T_X, half>::value) {
            NsReduceMeanWithCount::ReduceMeanWithCount<half, float, METHOD, SMALL_BLOCK_WIDTH, SMALL_REDUCE_METHOD> op;
            op.Init(x, count, count_sum, y, workspace, &tilingData);
            op.ProcessB();
        } else if constexpr(std::is_same<D_T_X, bfloat16_t>::value) {
            NsReduceMeanWithCount::ReduceMeanWithCount<bfloat16_t, float, METHOD, SMALL_BLOCK_WIDTH, SMALL_REDUCE_METHOD> op;
            op.Init(x, count, count_sum, y, workspace, &tilingData);
            op.ProcessB();
        }
    }
    static_assert(
        METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_0 ||
        METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_1,
        "Unsupported METHOD"
    );
}
