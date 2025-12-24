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
 * \file relu_grad.cpp
 * \brief
*/

#include "relu_grad.h"

enum class ReluGradTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_UINT8 = 1,
    TILING_KEY_EXAMPLE_INT32 = 2,
    // TILING_KEY_EXAMPLE_OTHER = 2,
};
template <uint32_t schMode>
__global__ __aicore__ void relu_grad(GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops, GM_ADDR workspace, GM_ADDR tiling)
{
     // REGISTER_TILING_DEFAULT(SqrtTilingData);
     REGISTER_TILING_DEFAULT(ReluGradTilingData);
     GET_TILING_DATA_WITH_STRUCT(ReluGradTilingData, tilingData, tiling);
     NsReluGrad::KernelReluGrad<float> op;
     op.Init(gradients, features, backprops, &tilingData);
     op.Process();
     //if constexpr(schMode==static_cast<uint32_t>(ReluGradTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
     //        NsReluGrad::KernelReluGrad<float> op;
     //        // op.Init(dy, x, dx, &tilingData);
     //        op.Init(gradients, features, backprops, &tilingData);
     //        op.Process();
     //}  else if constexpr(schMode==static_cast<uint32_t>(ReluGradTilingKey::TILING_KEY_EXAMPLE_UINT8)) {
     //        NsReluGrad::KernelReluGrad<uint8_t> op;
     //        op.Init(gradients, features, backprops, &tilingData);
     //        op.Process();
     //}  else if constexpr(schMode==static_cast<uint32_t>(ReluGradTilingKey::TILING_KEY_EXAMPLE_INT32)) {
     //        NsReluGrad::KernelReluGrad<int> op;
     //        op.Init(gradients, features, backprops, &tilingData);
     //        op.Process();
     //} else {
     //        NsReluGrad::KernelReluGrad<float> op;
     //        op.Init(gradients, features, backprops, &tilingData);
     //        op.Process();
     //}
}
