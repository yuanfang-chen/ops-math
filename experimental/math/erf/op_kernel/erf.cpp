/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file erf.cpp
 * \brief
*/

#include "erf.h"

enum class ErfTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT_1 = 0,
    TILING_KEY_EXAMPLE_FLOAT_2 = 1,
    TILING_KEY_EXAMPLE_OTHER_1 = 2,
    TILING_KEY_EXAMPLE_OTHER_2 = 3
};
template <uint32_t schMode>
__global__ __aicore__ void erf(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
     REGISTER_TILING_DEFAULT(ErfTilingData);
     GET_TILING_DATA_WITH_STRUCT(ErfTilingData, tilingData, tiling); 
     AscendC::TPipe pipe;
    if constexpr (schMode == static_cast<uint32_t>(ErfTilingKey::TILING_KEY_EXAMPLE_FLOAT_1)) {
        MyErf::KernelErf_FLOAT_1<DTYPE_X,DTYPE_Y> op; 
        op.Init(x, y,tilingData.smallCoreDataNum,tilingData.bigCoreDataNum, tilingData.finalBigTileNum,tilingData.finalSmallTileNum, tilingData.tileDataNum,tilingData.smallTailDataNum, tilingData.bigTailDataNum,tilingData.tailBlockNum,&pipe);
        op.Process();                       // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(ErfTilingKey::TILING_KEY_EXAMPLE_FLOAT_2)) {
        MyErf::KernelErf_FLOAT_2<DTYPE_X,DTYPE_Y> op; 
        op.Init(x, y,tilingData.smallCoreDataNum,tilingData.bigCoreDataNum, tilingData.finalBigTileNum,tilingData.finalSmallTileNum, tilingData.tileDataNum,tilingData.smallTailDataNum, tilingData.bigTailDataNum,tilingData.tailBlockNum,&pipe);
        op.Process();                         // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(ErfTilingKey::TILING_KEY_EXAMPLE_OTHER_1)) {
        MyErf::KernelErf_OTHER_1<DTYPE_X,DTYPE_Y> op; 
        op.Init(x, y,tilingData.smallCoreDataNum,tilingData.bigCoreDataNum, tilingData.finalBigTileNum,tilingData.finalSmallTileNum, tilingData.tileDataNum,tilingData.smallTailDataNum, tilingData.bigTailDataNum,tilingData.tailBlockNum,&pipe);
        op.Process();       
    }
    else if constexpr (schMode == static_cast<uint32_t>(ErfTilingKey::TILING_KEY_EXAMPLE_OTHER_2)) {
        MyErf::KernelErf_OTHER_2<DTYPE_X,DTYPE_Y> op; 
        op.Init(x, y,tilingData.smallCoreDataNum,tilingData.bigCoreDataNum, tilingData.finalBigTileNum,tilingData.finalSmallTileNum, tilingData.tileDataNum,tilingData.smallTailDataNum, tilingData.bigTailDataNum,tilingData.tailBlockNum,&pipe);
        op.Process();               // 算子kernel实例执行
    }
              // 算子kernel实例执行
}
