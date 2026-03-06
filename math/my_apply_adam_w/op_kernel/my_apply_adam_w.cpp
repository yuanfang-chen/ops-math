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
 * @file my_apply_adam_w.cpp
 * @brief Kernel entry function for my_apply_adam_w operator
 */

#include "ascendc/ascend_c.h"
#include "my_apply_adam_w.h"
#include "my_apply_adam_w_tiling_data.h"

#define GET_TILING_DATA(tilingData, tiling) \
    auto tilingData = reinterpret_cast<MyApplyAdamWTilingData*>(tiling);

// Kernel entry function - uses template instantiation based on TilingKey
extern "C" __global__ __aicore__ void my_apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData->totalLength == 0) {
        return;
    }

    // Use TilingKey to select the appropriate data type version
    // DTYPE_FP32_AND_STEP_FLOAT_KEY = 105, DTYPE_FP32_AND_STEP_INT64_KEY = 106
    // DTYPE_FP16_AND_STEP_FLOAT_KEY = 103, DTYPE_FP16_AND_STEP_INT64_KEY = 104  
    // DTYPE_BF16_AND_STEP_FLOAT_KEY = 101, DTYPE_BF16_AND_STEP_INT64_KEY = 102
    if (tilingData->tilingKey == 105 || tilingData->tilingKey == 106) {
        TPipe pipe;
        KernelMyApplyAdamW<float> op;
        op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                beta1_power, beta2_power, tilingData);
        op.InitBuffer();
        op.Process();
    } else if (tilingData->tilingKey == 103 || tilingData->tilingKey == 104) {
        TPipe pipe;
        KernelMyApplyAdamW<half> op;
        op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                beta1_power, beta2_power, tilingData);
        op.InitBuffer();
        op.Process();
    } else if (tilingData->tilingKey == 101 || tilingData->tilingKey == 102) {
        TPipe pipe;
        KernelMyApplyAdamW<bfloat16_t> op;
        op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                beta1_power, beta2_power, tilingData);
        op.InitBuffer();
        op.Process();
    }
}

// No template instantiations needed - TilingKey handles dtype selection at runtime
