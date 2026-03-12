/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_v2.cpp
 * \brief Kernel entry for my_apply_adam_w_v2 operator
 */

#include "my_apply_adam_w_v2_impl.h"
#include "my_apply_adam_w_v2_struct.h"

// Kernel entry function (simplified parameter list, hyperparameters from tiling)
// Note: step tensor is received but not used in Phase 1 implementation (bias correction skipped)
extern "C" __global__ __aicore__ void my_apply_adam_w_v2(
    GM_ADDR var,           // 输入/输出：参数
    GM_ADDR m,             // 输入/输出：一阶动量
    GM_ADDR v,             // 输入/输出：二阶动量
    GM_ADDR grad,          // 输入：梯度
    GM_ADDR step,          // 输入：当前步数（Phase 1 未使用，但必须接收）
    GM_ADDR max_grad_norm, // 输入/输出：AMSGrad（可选）
    GM_ADDR workspace, 
    GM_ADDR tiling)        // 包含所有超参数：lr, beta1, beta2, epsilon, weight_decay, amsgrad, maximize
{
    // Get tiling data
    GET_TILING_DATA(tilingData, tiling);
    
    // For Phase 1, we only implement float32
    // TilingKey 0 = float32
    if (TILING_KEY_IS(0)) {
        MyApplyAdamWV2::MyApplyAdamWV2Op<float> op;
        // Pass step and max_grad_norm but they won't be used in Phase 1
        op.Init(var, m, v, grad, step, max_grad_norm, workspace, &tilingData);
        op.Process();
    }
}
