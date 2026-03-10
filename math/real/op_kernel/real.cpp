/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real.cpp
 * \brief real kernel
 */

#include "real_kernel.h"

using namespace AscendC;
using namespace RealNs;

// Tiling key constants
constexpr uint64_t COMPLEX32_MODE = 1UL;
constexpr uint64_t COMPLEX64_MODE = 2UL;
constexpr uint64_t FLOAT16_MODE = 4UL;
constexpr uint64_t FLOAT_MODE = 5UL;

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (workspace == nullptr) {
        return;
    }
    SetSysWorkspace(workspace);
    GM_ADDR userWs = GetUserWorkspace(workspace);
    if (userWs == nullptr) {
        return;
    }

    GET_TILING_DATA_WITH_STRUCT(RealTilingData, realTilingData, tiling);
    const RealTilingData* __restrict tilingData = &realTilingData;

    TPipe pipe;
    if (TILING_KEY_IS(COMPLEX32_MODE)) {
        RealKernel<half> op;
        op.Init(x, y, tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(COMPLEX64_MODE)) {
        RealKernel<float> op;
        op.Init(x, y, tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(FLOAT16_MODE)) {
        RealKernel<half> op;
        op.Init(x, y, tilingData, &pipe);
        op.Process();
    } else if (TILING_KEY_IS(FLOAT_MODE)) {
        RealKernel<float> op;
        op.Init(x, y, tilingData, &pipe);
        op.Process();
    }
}
