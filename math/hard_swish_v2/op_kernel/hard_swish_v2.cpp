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
 * \file hard_swish_v2.cpp
 * \brief HardSwishV2算子Kernel入口
 */
#include "hard_swish_v2.h"

extern "C" __global__ __aicore__ void hard_swish_v2(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(HardSwishV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishV2TilingData, tilingData, tiling);
    
    if (TILING_KEY_IS(static_cast<uint32_t>(HardSwishV2TilingKey::TILING_KEY_FLOAT))) {
        HardSwishV2Op::HardSwishV2<float> op;
        op.Init(x, y, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(static_cast<uint32_t>(HardSwishV2TilingKey::TILING_KEY_HALF))) {
        HardSwishV2Op::HardSwishV2<half> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
