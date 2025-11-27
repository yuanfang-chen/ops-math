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
 * \file round.cpp
 * \brief
*/
#include "kernel_operator.h"
#include "round.h"
#include "ascendc/host_api/tiling/template_argument.h"
#include "round_tiling_key.h"

enum class RoundTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_OTHER = 1,
};
template <uint32_t schMode>
__global__ __aicore__ void round(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    REGISTER_TILING_DEFAULT(RoundTilingData);                        
    GET_TILING_DATA_WITH_STRUCT(RoundTilingData, tiling_data, tiling); 
    if constexpr (schMode == 0) {
        MyRound::KernelRound<DTYPE_X, DTYPE_Y,true> op;
        op.Init(x, y, tiling_data.smallCoreDataNum, tiling_data.bigCoreDataNum, 
            tiling_data.finalBigTileNum, tiling_data.finalSmallTileNum,     
            tiling_data.tileDataNum, tiling_data.smallTailDataNum,         
            tiling_data.bigTailDataNum, tiling_data.tailBlockNum,tiling_data.decimals);
        op.Process(); 
        }
    if constexpr (schMode == 1){
        MyRound::KernelRound<DTYPE_X, DTYPE_Y,true> op;
        op.Init(x, y, tiling_data.smallCoreDataNum, tiling_data.bigCoreDataNum, 
            tiling_data.finalBigTileNum, tiling_data.finalSmallTileNum,     
            tiling_data.tileDataNum, tiling_data.smallTailDataNum,         
            tiling_data.bigTailDataNum, tiling_data.tailBlockNum,tiling_data.decimals);
        op.Process(); 
    }
    

}