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
 * \file round_trip_cast.cpp
 * \brief
 */

#include "round_trip_cast.h"


enum class RoundTripCastTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_BF16 = 1,
    TILING_KEY_EXAMPLE_FP16 = 2
};


template <uint32_t schMode>
__global__ __aicore__ void round_trip_cast(GM_ADDR x1, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RoundTripCastTilingData);
    GET_TILING_DATA_WITH_STRUCT(RoundTripCastTilingData, tilingData, tiling);

    int len = tilingData.totalLength;
    if constexpr (schMode == static_cast<uint32_t>(RoundTripCastTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        if ASCEND_IS_AIV{
            NsRoundTripCast::Hif8Vec<float> vec;
            vec.Init(x1, y, len);
            vec.Compute();
        }
    } else if constexpr (schMode == static_cast<uint32_t>(RoundTripCastTilingKey::TILING_KEY_EXAMPLE_BF16)){
        if ASCEND_IS_AIV{
            NsRoundTripCast::Hif8Vec<bfloat16_t> vec;
            vec.Init(x1, y, len);
            vec.Compute();
        }
    } else if constexpr (schMode == static_cast<uint32_t>(RoundTripCastTilingKey::TILING_KEY_EXAMPLE_FP16)){
        if ASCEND_IS_AIV{
            NsRoundTripCast::Hif8Vec<half> vec;
            vec.Init(x1, y, len);
            vec.Compute();
        }
    }
}

