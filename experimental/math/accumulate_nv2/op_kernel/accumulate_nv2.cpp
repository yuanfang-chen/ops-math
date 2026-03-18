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
 * \file accumulate_nv2.cpp
 * \brief
 */

#include "accumulate_nv2.h"

#define DOUBLE_BUFFER_NUM 2
#define SINGLE_BUFFER_NUM 1

enum class AccumulateNv2TilingKey : uint32_t
{
    TILING_KEY_ONE_INPUT = 0,
    TILING_KEY_INPUTS = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void accumulate_nv2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AccumulateNv2TilingData);
    GET_TILING_DATA_WITH_STRUCT(AccumulateNv2TilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    // 场景1
    if constexpr (schMode == static_cast<uint32_t>(AccumulateNv2TilingKey::TILING_KEY_ONE_INPUT))
    {
        MyAccumulateNv2::AccumulateNv2<DTYPE_X> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(AccumulateNv2TilingKey::TILING_KEY_INPUTS))
    {
        MyAccumulateNv2::AccumulateNv2<DTYPE_X> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
}
