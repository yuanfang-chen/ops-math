/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "adam_apply_one.h"
#include "adam_apply_one_tiling_key.h"

extern "C" __global__ __aicore__ void adam_apply_one(GM_ADDR m, GM_ADDR v, GM_ADDR grad,
                                                      GM_ADDR mOut, GM_ADDR vOut,
                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    if (TILING_KEY_IS(TILING_KEY_FP32)) {
        NsAdamApplyOne::AdamApplyOne<float> op;
        op.Init(m, v, grad, mOut, vOut, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_FP16)) {
        NsAdamApplyOne::AdamApplyOne<half> op;
        op.Init(m, v, grad, mOut, vOut, &tilingData);
        op.Process();
    }
}
