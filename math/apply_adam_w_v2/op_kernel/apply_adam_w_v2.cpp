/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#include "apply_adam_w_v2.h"
#include "apply_adam_w_v2_tiling_key.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void apply_adam_w_v2(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }

    TPipe tPipe;
    GM_ADDR userWorkspace = GetUserWorkspace(workspace);
    if (userWorkspace == nullptr) {
        return;
    }

    GET_TILING_DATA(tilingData, tiling);

    // 模板选择：根据 TilingKey 选择不同的模板
    if (TILING_KEY_IS(0)) {
        // FP32 模板
        KernelApplyAdamWV2<float> op;
        op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                beta1_power, beta2_power, userWorkspace, tiling);
        op.Process();
        tPipe.Destroy();
    } else if (TILING_KEY_IS(1)) {
        // FP16 模板
        KernelApplyAdamWV2<half> op;
        op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                beta1_power, beta2_power, userWorkspace, tiling);
        op.Process();
        tPipe.Destroy();
    } else if (TILING_KEY_IS(2)) {
        // BF16 模板
        KernelApplyAdamWV2<bfloat16_t> op;
        op.Init(var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
                beta1_power, beta2_power, userWorkspace, tiling);
        op.Process();
        tPipe.Destroy();
    }
}
