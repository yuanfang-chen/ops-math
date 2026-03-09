/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file real.cpp
 * \brief Real operator kernel implementation for Ascend910B
 * y = real(x)
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "real_tiling_def.h"

using namespace AscendC;

constexpr uint64_t FLOAT16_MODE = 4UL;
constexpr uint64_t FLOAT_MODE = 5UL;

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RealTilingData);
    GET_TILING_DATA_WITH_STRUCT(RealTilingData, tilingData, tiling);

    // Get block info
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockLength = (blockIdx == tilingData.formerNum - 1) ?
        tilingData.tailLength : tilingData.formerLength;
    uint32_t blockOffset = blockIdx * tilingData.formerLength;

    if (TILING_KEY_IS(FLOAT16_MODE)) {
        // float16 -> float16: identity
        GlobalTensor<half> xGm;
        GlobalTensor<half> yGm;
        xGm.SetGlobalBuffer((__gm__ half*)x + blockOffset);
        yGm.SetGlobalBuffer((__gm__ half*)y + blockOffset);

        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, blockLength * sizeof(half));

        LocalTensor<half> xLocal = ubBuf.Get<half>();
        DataCopy(xLocal, xGm, blockLength);
        DataCopy(yGm, xLocal, blockLength);
    } else if (TILING_KEY_IS(FLOAT_MODE)) {
        // float -> float: identity
        GlobalTensor<float> xGm;
        GlobalTensor<float> yGm;
        xGm.SetGlobalBuffer((__gm__ float*)x + blockOffset);
        yGm.SetGlobalBuffer((__gm__ float*)y + blockOffset);

        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, blockLength * sizeof(float));

        LocalTensor<float> xLocal = ubBuf.Get<float>();
        DataCopy(xLocal, xGm, blockLength);
        DataCopy(yGm, xLocal, blockLength);
    }
}
