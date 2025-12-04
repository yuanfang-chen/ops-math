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
 * \file sign.h
 * \brief
 */
#ifndef SIGN_H
#define SIGN_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "sign_tiling_data.h"
#include "sign_tiling_key.h"

namespace MySign {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X>
class KernelSign {
public:
    __aicore__ inline KernelSign(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNuma);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp2;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp3;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp4;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp5;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp6;
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> yGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename TYPE_X>
__aicore__ inline void KernelSign<TYPE_X>::Init(
    GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
    uint64_t tailBlockNum)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = bigCoreDataNum * coreId;
    this->tileDataNum = tileDataNum;
    if (coreId < tailBlockNum) {
        this->coreDataNum = bigCoreDataNum;
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
    } else {
        this->coreDataNum = smallCoreDataNum;
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        globalBufferIndex -= (bigCoreDataNum - smallCoreDataNum) * (coreId - tailBlockNum);
    }
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    if constexpr (!std::is_same_v<TYPE_X, int32_t>) {
        if constexpr (std::is_same_v<TYPE_X, bfloat16_t>) {
            pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp4, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp5, this->tileDataNum * sizeof(half));
            pipe.InitBuffer(tmp6, this->tileDataNum * sizeof(half));
        }else if constexpr (std::is_same_v<TYPE_X, half>)
            pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(half));
            pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(half));
            pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(half));
        }else{
            pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp4, this->tileDataNum * sizeof(half));
            pipe.InitBuffer(tmp5, this->tileDataNum * sizeof(half));
    }

}

template <typename TYPE_X>
__aicore__ inline void KernelSign<TYPE_X>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelSign<TYPE_X>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> yLocal = outQueueY.DeQue<TYPE_X>();
    AscendC::DataCopy(yGm[progress * this->tileDataNum], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelSign<TYPE_X>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> yLocal = outQueueY.AllocTensor<TYPE_X>();
    if constexpr (std::is_same_v<TYPE_X, int32_t>) {
        AscendC::Maxs(xLocal, xLocal, -1, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(yLocal, xLocal, 1, this->processDataNum);
    } else if constexpr (std::is_same_v<TYPE_X, bfloat16_t>) {
        AscendC::LocalTensor<float> xFP32 = tmp3.Get<float>();
        AscendC::LocalTensor<float> zeroTensor = tmp4.Get<float>();
        AscendC::LocalTensor<float> gt = tmp1.Get<float>();
        AscendC::LocalTensor<float> lt = tmp2.Get<float>();
        AscendC::LocalTensor<half> tmp = tmp5.Get<half>();
        AscendC::LocalTensor<half> tmp2 = tmp6.Get<half>();
        AscendC::Duplicate(zeroTensor, 0.0f, this->processDataNum);
        AscendC::Cast(xFP32, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(gt, xFP32, zeroTensor, AscendC::CMPMODE::GT, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(lt, xFP32, zeroTensor, AscendC::CMPMODE::LT, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmp, gt, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmp2, lt, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(tmp, tmp, tmp2, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, tmp, AscendC::RoundMode::CAST_RINT, this->processDataNum);
    } else if constexpr (std::is_same_v<TYPE_X, half>) {
        AscendC::LocalTensor<half> gt = tmp1.Get<half>();
        AscendC::LocalTensor<half> lt = tmp2.Get<half>();
        AscendC::LocalTensor<half> zeroTensor = tmp3.Get<half>();
        AscendC::Duplicate(zeroTensor, (half)0.0f, this->processDataNum);
        AscendC::Compare(gt, xLocal, zeroTensor, AscendC::CMPMODE::GT, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(lt, xLocal, zeroTensor, AscendC::CMPMODE::LT, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(yLocal, gt, lt, this->processDataNum);
    } else {
        AscendC::LocalTensor<float> gt = tmp1.Get<float>();
        AscendC::LocalTensor<float> lt = tmp2.Get<float>();
        AscendC::LocalTensor<float> zeroTensor = tmp3.Get<float>();
        AscendC::LocalTensor<half> tmp = tmp4.Get<half>();
        AscendC::LocalTensor<half> tmp2 = tmp5.Get<half>();
        AscendC::Duplicate(zeroTensor, 0.0f, this->processDataNum);
        AscendC::Compare(gt, xLocal, 0, AscendC::CMPMODE::GT, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Compare(lt, xLocal, 0, AscendC::CMPMODE::LT, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmp, gt, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmp2, lt, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub(tmp, tmp, tmp2, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, tmp, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    }
    outQueueY.EnQue<TYPE_X>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename TYPE_X>
__aicore__ inline void KernelSign<TYPE_X>::Process()
{
    int32_t loopCount = this->tileNum;
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    this->processDataNum = this->tailDataNum;
    CopyIn(loopCount - 1);
    Compute(loopCount - 1);
    CopyOut(loopCount - 1);
}

} // namespace MySign
#endif // SIGN_H
