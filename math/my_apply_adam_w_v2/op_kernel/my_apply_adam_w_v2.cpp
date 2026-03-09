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
 * \file my_apply_adam_w_v2.cpp
 * \brief Kernel entry for my_apply_adam_w_v2 operator
 */

#include "my_apply_adam_w_v2_impl.h"
#include "../op_host/my_apply_adam_w_v2_tiling.h"

// Kernel entry function
extern "C" __global__ __aicore__ void my_apply_adam_w_v2(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR max_grad_norm,
    GM_ADDR grad, GM_ADDR step, GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR lr, GM_ADDR weight_decay, GM_ADDR beta1, GM_ADDR beta2, GM_ADDR epsilon,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // Get tiling data
    GET_TILING_DATA(tilingData, tiling);
    
    // For Phase 1, we only implement float32
    // TilingKey 0 = float32
    if (TILING_KEY_IS(0)) {
        MyApplyAdamWV2::MyApplyAdamWV2Op<float> op;
        op.Init(var, m, v, grad, max_grad_norm, workspace, &tilingData);
        op.Process();
    }
}
