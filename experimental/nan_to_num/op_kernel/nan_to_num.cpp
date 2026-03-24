/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nan_to_num.cpp
 * \brief
*/

#include "nan_to_num.h"

enum class NanToNumTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_ZERO = 0,
    TILING_KEY_EXAMPLE_ONE = 1,
};
template <uint32_t schMode>
__global__ __aicore__ void nan_to_num(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NanToNumTilingData);
    GET_TILING_DATA_WITH_STRUCT(NanToNumTilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); 
    if constexpr (schMode == static_cast<uint32_t>(NanToNumTilingKey::TILING_KEY_EXAMPLE_ONE)) {
        MyNanToNum::KernelNanToNum<DTYPE_X, DTYPE_Y, true> op;
        op.Init(x, y, tilingData.smallCoreDataNum,
                tilingData.bigCoreDataNum, tilingData.bigCoreLoopNum,
                tilingData.smallCoreLoopNum, tilingData.ubPartDataNum,
                tilingData.smallCoreTailDataNum, tilingData.bigCoreTailDataNum,
                tilingData.tailBlockNum, tilingData.nan, tilingData.posinf, tilingData.neginf);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(ErfTilingKey::TILING_KEY_EXAMPLE_ZERO)) {
        MyNanToNum::KernelNanToNum<DTYPE_X, DTYPE_Y, false> op;
        op.Init(x, y, tilingData.smallCoreDataNum,
              tilingData.bigCoreDataNum, tilingData.bigCoreLoopNum,
              tilingData.smallCoreLoopNum, tilingData.ubPartDataNum,
              tilingData.smallCoreTailDataNum, tilingData.bigCoreTailDataNum,
              tilingData.tailBlockNum, tilingData.nan, tilingData.posinf, tilingData.neginf);
        op.Process();
    }
}