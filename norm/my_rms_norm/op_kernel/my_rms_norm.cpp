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
 * \file my_rms_norm.cpp
 * \brief MyRmsNorm kernel implementation
 */

#include "kernel_operator.h"
#include "my_rms_norm.h"

using namespace MyRmsNormKernelNs;

template <uint64_t dTypeX, uint64_t dTypeWeight, uint64_t dTypeY>
__global__ __aicore__ void my_rms_norm(GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }

    REGISTER_TILING_DEFAULT(MyRmsNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyRmsNormTilingData, tilingData, tiling);

    if constexpr (dTypeX == MY_RMS_NORM_TPL_FP16) {
        MyRmsNormKernel<half> op;
        op.Init(x, weight, y, userWS, &tilingData);
        op.Process();
    } else if constexpr (dTypeX == MY_RMS_NORM_TPL_FP32) {
        MyRmsNormKernel<float> op;
        op.Init(x, weight, y, userWS, &tilingData);
        op.Process();
    } else if constexpr (dTypeX == MY_RMS_NORM_TPL_BF16) {
        MyRmsNormKernel<half> op;  // BF16 uses same storage as FP16
        op.Init(x, weight, y, userWS, &tilingData);
        op.Process();
    }
}
