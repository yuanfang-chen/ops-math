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
 * \file hard_swish.cpp
 * \brief hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
 */

#include "hard_swish.h"
#include "arch32/hard_swish_tiling_struct.h"

using namespace HardSwishKernel;
using namespace AscendC;

extern "C" __global__ __aicore__ void hard_swish_kernel(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KernelHardSwish op;
    op.Init(x, y, workspace, tiling);
    op.Process();
}

__aicore__ inline void KernelHardSwish::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA_WITH_STRUCT(HardSwishNs::HardSwishTilingData, tilingData, tiling);
    this->totalLength = tilingData.totalLength;
    this->tileDataNum = tilingData.tileDataNum;
    this->tileNum = tilingData.tileNum;
    this->tailDataNum = this->totalLength - (this->tileNum - 1) * this->tileDataNum;
    if (this->tailDataNum == 0 || this->tailDataNum > this->tileDataNum) {
        this->tailDataNum = this->tileDataNum;
    }

    xGm.SetGlobalBuffer((__gm__ DTYPE_X*)x, this->totalLength);
    yGm.SetGlobalBuffer((__gm__ DTYPE_X*)y, this->totalLength);

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(DTYPE_X));
    pipe.InitBuffer(tmpBuf1, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf2, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf3, this->tileDataNum * sizeof(float));
    pipe.InitBuffer(tmpBuf4, this->tileDataNum * sizeof(float));
}

__aicore__ inline void KernelHardSwish::CopyIn(int32_t progress)
{
    LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
    DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

__aicore__ inline void KernelHardSwish::Compute(int32_t progress)
{
    LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
    LocalTensor<DTYPE_X> yLocal = outQueueY.AllocTensor<DTYPE_X>();

    LocalTensor<float> xFp32 = tmpBuf1.Get<float>();
    LocalTensor<float> tmp1 = tmpBuf2.Get<float>();
    LocalTensor<float> tmp2 = tmpBuf3.Get<float>();
    LocalTensor<float> resultFp32 = tmpBuf4.Get<float>();

    Cast(xFp32, xLocal, RoundMode::CAST_NONE, this->processDataNum);
    
    Adds(tmp1, xFp32, 3.0f, this->processDataNum);
    
    Maxs(tmp2, tmp1, 0.0f, this->processDataNum);
    
    Mins(tmp1, tmp2, 6.0f, this->processDataNum);
    
    Divs(tmp2, tmp1, 6.0f, this->processDataNum);
    
    Mul(resultFp32, xFp32, tmp2, this->processDataNum);
    
    Cast(yLocal, resultFp32, RoundMode::CAST_NONE, this->processDataNum);

    outQueueY.EnQue<DTYPE_X>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

__aicore__ inline void KernelHardSwish::CopyOut(int32_t progress)
{
    LocalTensor<DTYPE_X> yLocal = outQueueY.DeQue<DTYPE_X>();
    DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

__aicore__ inline void KernelHardSwish::Process()
{
    int32_t loopCount = this->tileNum;
    if (loopCount <= 0) {
        return;
    }
    
    for (int32_t i = 0; i < loopCount - 1; i++) {
        this->processDataNum = this->tileDataNum;
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}
