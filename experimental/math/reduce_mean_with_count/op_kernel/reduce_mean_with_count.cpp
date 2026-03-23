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
 * \brief
 */

#include "reduce_mean_with_count.h"


template <int D_T_X, int METHOD>
__global__ __aicore__ void reduce_mean_with_count(GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReduceMeanWithCountTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceMeanWithCountTilingData, tilingData, tiling);

    if constexpr(D_T_X==REDUCE_MEAN_WITH_COUNT_FLOAT) {
    AscendC::PRINTF("DTX == float\n");
        NsReduceMeanWithCount::ReduceMeanWithCount<float, float> op;
        op.InitA(x, count, count_sum, y, workspace, &tilingData);
        op.ProcessA();
    } else if constexpr(D_T_X==REDUCE_MEAN_WITH_COUNT_HALF) {
    AscendC::PRINTF("DTX == half\n");
        // 如何判断？
        NsReduceMeanWithCount::ReduceMeanWithCount<half, float> op;
        op.InitA(x, count, count_sum, y, workspace, &tilingData);
        op.ProcessA();
    } else if constexpr(D_T_X==REDUCE_MEAN_WITH_COUNT_BF) {
        AscendC::PRINTF("DTX == bfloat16\n");
        // 不能转half
        NsReduceMeanWithCount::ReduceMeanWithCount<bfloat16_t, float> op;
        op.InitA(x, count, count_sum, y, workspace, &tilingData);
        op.ProcessA();
    } else {
        static_assert(D_T_X==REDUCE_MEAN_WITH_COUNT_FLOAT || D_T_X==REDUCE_MEAN_WITH_COUNT_HALF || D_T_X==REDUCE_MEAN_WITH_COUNT_BF, "invalid type");
    }

    
}
