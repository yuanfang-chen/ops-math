/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file my_apply_adam_w_apt.cpp
 * @brief Kernel entry function for my_apply_adam_w operator
 * 
 * Fixed for compilation:
 * 1. Removed tiling key template mechanism
 * 2. Use GlobalTensor::GetValue to read tiling data
 * 3. Only FP32 support
 */

#include "kernel_operator.h"
#include "my_apply_adam_w.h"

using namespace MyApplyAdamWNs;

// Kernel entry function - FP32 only, no template
extern "C" __global__ __aicore__ void my_apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    // Use GlobalTensor::GetValue to read tiling data
    GlobalTensor<int64_t> tilingGM;
    tilingGM.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tiling), 3);

    MyApplyAdamWNs::MyApplyAdamWKernalTilingData tilingData;
    tilingData.totalLength = tilingGM.GetValue(0);
    tilingData.tileNum = tilingGM.GetValue(1);
    tilingData.tileLength = tilingGM.GetValue(2);

    if (tilingData.totalLength == 0) {
        return;
    }

    // FP32 only version
    KernelMyApplyAdamW<float> op;
    op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
            beta1_power, beta2_power, tilingData);
    op.Process();
}
