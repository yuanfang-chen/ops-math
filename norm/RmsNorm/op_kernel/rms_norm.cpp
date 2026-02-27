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
 * \file rms_norm.cpp
 * \brief RmsNorm kernel implementation
 */

#include "kernel_operator.h"
#include "rms_norm.h"
#include "arch32/rms_norm_tiling_key.h"

using namespace AscendC;

template<typename DTYPE_X, typename DTYPE_WEIGHT, typename DTYPE_Y, uint32_t schMode>
__global__ __aicore__ void rms_norm(GM_ADDR x, GM_ADDR weight, GM_ADDR y, 
                                     GM_ADDR workspace, GM_ADDR tiling)
{
    if (g_coreType == AIC) {
        return;
    }
    
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWS = GetUserWorkspace(workspace);
    if (userWS == nullptr) {
        return;
    }
    
    REGISTER_TILING_DEFAULT(RmsNormTilingData);
    GET_TILING_DATA_WITH_STRUCT(RmsNormTilingData, tilingData, tiling);
    
    using PromoteType = float;
    
    RmsNormKernel<DTYPE_X, DTYPE_WEIGHT, DTYPE_Y, PromoteType> op;
    op.Init(x, weight, y, userWS, &tilingData);
    op.Process();
}
