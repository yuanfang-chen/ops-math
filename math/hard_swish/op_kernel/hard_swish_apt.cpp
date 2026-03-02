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
 * \file hard_swish_apt.cpp
 * \brief hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch32/hard_swish_tiling_struct.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

class KernelHardSwish {
public:
    __aicore__ inline KernelHardSwish() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint64_t totalLength, uint64_t tileDataNum, uint64_t tileNum)
    {
        this->totalLength = totalLength;
        this->tileDataNum = tileDataNum;
        this->tileNum = tileNum;
        
        // 边界检查：避免除零和无效参数
        if (this->tileNum == 0) {
            this->tileNum = 1;
        }
        if (this->tileDataNum == 0) {
            this->tileDataNum = this->totalLength;
        }
        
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
        pipe.InitBuffer(constBuf, this->tileDataNum * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        int32_t loopCount = this->tileNum;
        if (loopCount <= 0) {
            return;
        }
        
        for (int32_t i = 0; i < loopCount; i++) {
            if (i < loopCount - 1) {
                this->processDataNum = this->tileDataNum;
            } else {
                this->processDataNum = this->tailDataNum;
            }
            
            CopyIn(i);
            Compute(i);
            CopyOut(i);
        }
    }

private:
    __aicore__ inline void CopyIn(int32_t progress)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.AllocTensor<DTYPE_X>();
        DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void Compute(int32_t progress)
    {
        LocalTensor<DTYPE_X> xLocal = inQueueX.DeQue<DTYPE_X>();
        LocalTensor<DTYPE_X> yLocal = outQueueY.AllocTensor<DTYPE_X>();

        LocalTensor<float> xFp32 = tmpBuf1.Get<float>();
        LocalTensor<float> tmp1 = tmpBuf2.Get<float>();
        LocalTensor<float> constTensor = constBuf.Get<float>();

        Cast(xFp32, xLocal, RoundMode::CAST_NONE, this->processDataNum);
        
        Adds(tmp1, xFp32, 3.0f, this->processDataNum);
        Maxs(tmp1, tmp1, 0.0f, this->processDataNum);
        Mins(tmp1, tmp1, 6.0f, this->processDataNum);
        
        float scalarVal = 6.0f;
        Duplicate(constTensor, scalarVal, this->processDataNum);
        Div(tmp1, tmp1, constTensor, this->processDataNum);
        Mul(tmp1, xFp32, tmp1, this->processDataNum);
        
        Cast(yLocal, tmp1, RoundMode::CAST_ROUND, this->processDataNum);

        outQueueY.EnQue<DTYPE_X>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(int32_t progress)
    {
        LocalTensor<DTYPE_X> yLocal = outQueueY.DeQue<DTYPE_X>();
        DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
        outQueueY.FreeTensor(yLocal);
    }

private:
    TPipe pipe;

    TQue<TPosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueY;

    TBuf<TPosition::VECCALC> tmpBuf1;
    TBuf<TPosition::VECCALC> tmpBuf2;
    TBuf<TPosition::VECCALC> constBuf;

    GlobalTensor<DTYPE_X> xGm;
    GlobalTensor<DTYPE_X> yGm;

    uint64_t totalLength;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

extern "C" __global__ __aicore__ void hard_swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(HardSwishTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishTilingData, tilingData, tiling);
    
    KernelHardSwish op;
    op.Init(x, y, tilingData.totalLength, tilingData.tileDataNum, tilingData.tileNum);
    op.Process();
}
