/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_div_bool.h
 * \brief
*/
#ifndef REALDIVBOOL_H
#define REALDIVBOOL_H

#include "real_div_base.h"

namespace MyRealDiv {

/*
fp32 fp16 bfp16 normal div
int32 cast fp32 div + compare select
bool
*/

using namespace AscendC;
    
template <uint64_t BUFFER_NUM>
class KernelRealDivBool {
public:
    __aicore__ inline KernelRealDivBool(){};

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, uint64_t smallCoreDataNum,
                                uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
                                uint64_t finalSmallTileNum, uint64_t tileDataNum,
                                uint64_t smallTailDataNum, uint64_t bigTailDataNum,
                                uint64_t tailBlockNum, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInAndCompute(int32_t progress, int32_t offset);
    __aicore__ inline void CopyOut(int32_t progress, int32_t offset);

private:
    TPipe* pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> castTmp, halfCastTmp;
    GlobalTensor<int8_t> x1Gm;
    GlobalTensor<int8_t> x2Gm;
    GlobalTensor<float> yGm;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

template <uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDivBool<BUFFER_NUM>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, uint64_t smallCoreDataNum,
                                uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
                                uint64_t finalSmallTileNum, uint64_t tileDataNum,
                                uint64_t smallTailDataNum, uint64_t bigTailDataNum,
                                uint64_t tailBlockNum, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreNum = GetBlockIdx();
    uint32_t globalBufferIndex = bigCoreDataNum * GetBlockIdx();
    this->tileDataNum = tileDataNum;
    this->pipe = pipeIn;
    if (coreNum < tailBlockNum)
    {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    }
    else
    {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (GetBlockIdx() - tailBlockNum);
    }
    x1Gm.SetGlobalBuffer((__gm__ int8_t *)x1 + globalBufferIndex, this->coreDataNum);
    x2Gm.SetGlobalBuffer((__gm__ int8_t *)x2 + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ float *)y + globalBufferIndex, this->coreDataNum);
    pipe->InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(int8_t) * 2);
    pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(float));
    pipe->InitBuffer(castTmp, this->tileDataNum * sizeof(float));
    pipe->InitBuffer(halfCastTmp, this->tileDataNum * sizeof(half));
}

template <uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDivBool<BUFFER_NUM>::CopyInAndCompute(int32_t progress, int32_t offset)
{
    LocalTensor<int8_t> x1Local = inQueueX.template AllocTensor<int8_t>();
    LocalTensor<int8_t> x2Local = x1Local[this->processDataNum];
    LocalTensor<half> xLocalHalf = halfCastTmp.Get<half>();
    LocalTensor<float> x2LocalFp = castTmp.Get<float>();
    LocalTensor<float> yLocal = outQueueY.template AllocTensor<float>();
    int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    DataCopy(x1Local, x1Gm[offset], this->processDataNum);
    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    Cast(xLocalHalf, x1Local, RoundMode::CAST_NONE, this->processDataNum);
    Cast(yLocal, xLocalHalf, RoundMode::CAST_NONE, this->processDataNum);
    DataCopy(x2Local, x2Gm[offset], this->processDataNum);
    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    Cast(xLocalHalf, x2Local, RoundMode::CAST_NONE, this->processDataNum);
    Cast(x2LocalFp, xLocalHalf, RoundMode::CAST_NONE, this->processDataNum);
    Div(yLocal, yLocal, x2LocalFp, this->processDataNum);
    inQueueX.template FreeTensor(x1Local);
    outQueueY.template EnQue<float>(yLocal);
}

template <uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDivBool<BUFFER_NUM>::CopyOut(int32_t progress, int32_t offset)
{
    LocalTensor<float> yLocal = outQueueY.template DeQue<float>();
    DataCopy(yGm[offset], yLocal, this->processDataNum);
    outQueueY.template FreeTensor(yLocal);
}

template <uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDivBool<BUFFER_NUM>::Process()
{
    int32_t loopCount = this->tileNum - 1;
    this->processDataNum = this->tileDataNum;
    int32_t offset = 0;
    for (int32_t i = 0; i < loopCount; i++, offset+=this->tileDataNum)
    {
        CopyInAndCompute(i, offset);
        CopyOut(i, offset);
    }
    this->processDataNum = this->tailDataNum;
    CopyInAndCompute(loopCount, offset);
    CopyOut(loopCount, offset);
}

} // namespace KernelRealDivBool
#endif // REALDIVBOOL_H