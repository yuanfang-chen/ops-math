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
 * \file real_div.h
 * \brief
*/
#ifndef REALDIV_H
#define REALDIV_H

#include "real_div_base.h"

namespace MyRealDiv {

/*
fp32 fp16 bfp16 normal div
int32 cast fp32 div + compare select
bool
*/

using namespace AscendC;

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM>
class KernelRealDiv {
public:
    __aicore__ inline KernelRealDiv(){};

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
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> xCastTmp;
    GlobalTensor<TYPE_X> x1Gm;
    GlobalTensor<TYPE_X> x2Gm;
    GlobalTensor<TYPE_Y> yGm;
    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDiv<TYPE_X, TYPE_Y, BUFFER_NUM>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, uint64_t smallCoreDataNum,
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
    x1Gm.SetGlobalBuffer((__gm__ TYPE_X *)x1 + globalBufferIndex, this->coreDataNum);
    x2Gm.SetGlobalBuffer((__gm__ TYPE_X *)x2 + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_Y *)y + globalBufferIndex, this->coreDataNum);
    pipe->InitBuffer(inQueue, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X) * 2);
    pipe->InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
    if constexpr ( std::is_same_v<TYPE_X, bfloat16_t>)
    {
        pipe->InitBuffer(xCastTmp, this->tileDataNum * sizeof(float));
    }
    if constexpr ( std::is_same_v<TYPE_X, half>)
    {
        #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
        #else
            pipe->InitBuffer(xCastTmp, this->tileDataNum * sizeof(float));
        #endif
    }
}

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDiv<TYPE_X, TYPE_Y, BUFFER_NUM>::CopyInAndCompute(int32_t progress, int32_t offset)
{    
    LocalTensor<TYPE_X> x1Local = inQueue.template AllocTensor<TYPE_X>();
    LocalTensor<TYPE_X> x2Local = x1Local[this->processDataNum];
    LocalTensor<TYPE_Y> yLocal = outQueueY.template AllocTensor<TYPE_Y>();
    int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    if constexpr ( std::is_same_v<TYPE_X, bfloat16_t>)
    {
        LocalTensor<float> x1LocalFp = xCastTmp.Get<float>();
        LocalTensor<float> x2LocalFp = x1Local.template ReinterpretCast<float>();
        DataCopy(x1Local, x1Gm[offset], this->processDataNum);
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        Cast(x1LocalFp, x1Local, RoundMode::CAST_NONE, this->processDataNum);
        DataCopy(x2Local, x2Gm[offset], this->processDataNum);
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        Cast(x2LocalFp, x2Local, RoundMode::CAST_NONE, this->processDataNum);
        Div(x1LocalFp, x1LocalFp, x2LocalFp, this->processDataNum);
        Cast(yLocal, x1LocalFp, RoundMode::CAST_RINT, this->processDataNum);
    }
    else if constexpr ( std::is_same_v<TYPE_X, int32_t>)
    {
        LocalTensor<float> x1LocalFp = x1Local.template ReinterpretCast<float>();
        LocalTensor<float> x2LocalFp = x2Local.template ReinterpretCast<float>();
        DataCopy(x1Local, x1Gm[offset], this->processDataNum);
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        Cast(x1LocalFp, x1Local, RoundMode::CAST_NONE, this->processDataNum);
        DataCopy(x2Local, x2Gm[offset], this->processDataNum);
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        Cast(x2LocalFp, x2Local, RoundMode::CAST_NONE, this->processDataNum);
        Div(x1LocalFp, x1LocalFp, x2LocalFp, this->processDataNum);
        Cast(yLocal, x1LocalFp, RoundMode::CAST_TRUNC, this->processDataNum);
    }
    else if constexpr ( std::is_same_v<TYPE_X, half>)
    {
        #if defined(HIGH_PERFORMANCE) && HIGH_PERFORMANCE == 1
            DataCopy(x1Local, x1Gm[offset], this->processDataNum);
            DataCopy(x2Local, x2Gm[offset], this->processDataNum);
            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
            Div(yLocal, x1Local, x2Local, this->processDataNum);
        #else
            int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            int32_t eventIDVToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            LocalTensor<float> x1LocalFp = xCastTmp.Get<float>();
            LocalTensor<float> x2LocalFp = x1Local.template ReinterpretCast<float>();
            DataCopy(x1Local, x1Gm[offset], this->processDataNum);
            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
            Cast(x1LocalFp, x1Local, RoundMode::CAST_NONE, this->processDataNum);
            DataCopy(x2Local, x2Gm[offset], this->processDataNum);
            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
            Cast(x2LocalFp, x2Local, RoundMode::CAST_NONE, this->processDataNum);
            Div(x1LocalFp, x1LocalFp, x2LocalFp, this->processDataNum);
            Cast(yLocal, x1LocalFp, RoundMode::CAST_RINT, this->processDataNum);
        #endif
    }
    else
    {
        DataCopy(x1Local, x1Gm[offset], this->processDataNum);
        DataCopy(x2Local, x2Gm[offset], this->processDataNum);
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        Div(yLocal, x1Local, x2Local, this->processDataNum);
    }
    outQueueY.template EnQue<TYPE_Y>(yLocal);
    inQueue.template FreeTensor(x1Local);
}

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDiv<TYPE_X, TYPE_Y, BUFFER_NUM>::CopyOut(int32_t progress, int32_t offset)
{
    LocalTensor<TYPE_Y> yLocal = outQueueY.template DeQue<TYPE_Y>();
    DataCopy(yGm[offset], yLocal, this->processDataNum);
    outQueueY.template FreeTensor(yLocal);
}

template <typename TYPE_X, typename TYPE_Y, uint64_t BUFFER_NUM>
__aicore__ inline void KernelRealDiv<TYPE_X, TYPE_Y, BUFFER_NUM>::Process()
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

} // namespace KernelRealDiv
#endif // REALDIV_H