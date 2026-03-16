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
 * \file rsqrt_grad.cpp
 * \brief
 */

#include "rsqrt_grad.h"

enum class RsqrtGradTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_INT32 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void rsqrt_grad(GM_ADDR y, GM_ADDR grad_y, GM_ADDR grad_x, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RsqrtGradTilingData);
    GET_TILING_DATA_WITH_STRUCT(RsqrtGradTilingData, tilingData, tiling);

    if constexpr (schMode == static_cast<uint32_t>(RsqrtGradTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        MyRsqrtGrad::KernelRsqrtGrad<DTYPE_Y, DTYPE_GRAD_Y, DTYPE_GRAD_X> op; 
        op.Init(y, grad_y, grad_x, tilingData);
        op.Process();                      
    }

    if constexpr (schMode == static_cast<uint32_t>(RsqrtGradTilingKey::TILING_KEY_EXAMPLE_INT32)) {
        MyRsqrtGrad::KernelRsqrtGrad<DTYPE_Y, DTYPE_GRAD_Y, DTYPE_GRAD_X> op; 
        op.Init(y, grad_y, grad_x, tilingData);
        op.Process();                        
    }
}
