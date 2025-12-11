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
 * \file bitwise_and.h
 * \brief
 */
#ifndef BITWISE_AND_H
#define BITWISE_AND_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bitwise_and_tiling_data.h"
#include "bitwise_and_tiling_key.h"

namespace MyBitwiseAnd {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename TYPE_X, typename TYPE_Y>
class KernelBitwiseAnd {
public:
    __aicore__ inline KernelBitwiseAnd(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, GM_ADDR out, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1;
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> yGm;
    AscendC::GlobalTensor<TYPE_Y> outGm;
    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelBitwiseAnd<TYPE_X, TYPE_Y>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR out, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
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
    outGm.SetGlobalBuffer((__gm__ TYPE_Y*)out + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_Y));
    if constexpr (std::is_same_v<TYPE_X, int32_t>) {
        pipe.InitBuffer(tmp1, 2 * this->tileDataNum * sizeof(int16_t));
    }
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelBitwiseAnd<TYPE_X, TYPE_Y>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> yLocal = inQueueY.AllocTensor<TYPE_X>();
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    AscendC::DataCopy(yLocal, yGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
    inQueueY.EnQue(yLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelBitwiseAnd<TYPE_X, TYPE_Y>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_Y> outLocal = outQueueY.DeQue<TYPE_Y>();
    AscendC::DataCopy(outGm[progress * this->tileDataNum], outLocal, this->processDataNum);
    outQueueY.FreeTensor(outLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelBitwiseAnd<TYPE_X, TYPE_Y>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> yLocal = inQueueY.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_Y> outLocal = outQueueY.AllocTensor<TYPE_Y>();
    
    if constexpr (std::is_same_v<TYPE_X, int16_t> && std::is_same_v<TYPE_Y, int16_t>) {
        AscendC::And(outLocal, xLocal, yLocal, 512);
    } else if constexpr (std::is_same_v<TYPE_X, uint16_t> && std::is_same_v<TYPE_Y, uint16_t>) {
        AscendC::And(outLocal, xLocal, yLocal, 512);
    } else if constexpr (std::is_same_v<TYPE_X, int32_t> && std::is_same_v<TYPE_Y, int32_t>) {
        AscendC::LocalTensor<int16_t> tmpBase = tmp1.Get<int16_t>();
        AscendC::LocalTensor<int16_t> xCast = tmp1.Get<int16_t>(0);                // 起始偏移0，存放x的int16数据
        AscendC::LocalTensor<int16_t> yCast = tmp1.Get<int16_t>(this->tileDataNum);
        
        xCast = xLocal.template ReinterpretCast<int16_t>();
        yCast = yLocal.template ReinterpretCast<int16_t>();
        AscendC::LocalTensor<int16_t> outCast = outLocal.template ReinterpretCast<int16_t>();

        AscendC::And(outCast, xCast, yCast, 512);
        outLocal = outCast.template ReinterpretCast<int32_t>();
    }

    outQueueY.EnQue<TYPE_Y>(outLocal);
    inQueueX.FreeTensor(xLocal);
    inQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelBitwiseAnd<TYPE_X, TYPE_Y>::Process()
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

} // namespace MyBitwiseAnd
#endif // BITWISE_AND_H