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
 * \file floor.h
 * \brief
 */
#ifndef FLOOR_H
#define FLOOR_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "floor_tiling_data.h"
#include "floor_tiling_key.h"

namespace MyFloor {

using namespace AscendC;
    
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t DATA_COPY_ALIGN_BYTES = 32;  // DataCopy需要32字节对齐

template <typename TYPE_X>
class KernelFloor {
public:
    __aicore__ inline KernelFloor() {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);

private:
    AscendC::TPipe pipe;

    AscendC::TQue<AscendC::TPosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::TPosition::VECOUT, BUFFER_NUM> outQueueY;

    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf;

    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> yGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t tailDataNumAligned;
    uint64_t processDataNum;
};

template <typename TYPE_X>
__aicore__ inline void MyFloor::KernelFloor<TYPE_X>::Init(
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

    if constexpr (!std::is_same_v<TYPE_X, float32_t>) {
        pipe.InitBuffer(tmpBuf, this->tileDataNum * sizeof(float));
    }

    uint64_t tailBytes = this->tailDataNum * sizeof(TYPE_X);
    uint64_t alignBytes = (tailBytes + DATA_COPY_ALIGN_BYTES - 1) / DATA_COPY_ALIGN_BYTES * DATA_COPY_ALIGN_BYTES;
    uint64_t maxAvailableBytes = (this->coreDataNum - (this->tileNum - 1) * this->tileDataNum) * sizeof(TYPE_X);
    uint64_t copyBytes = (alignBytes < maxAvailableBytes) ? alignBytes : maxAvailableBytes;
    this->tailDataNumAligned = copyBytes / sizeof(TYPE_X);
}

template <typename TYPE_X>
__aicore__ inline void MyFloor::KernelFloor<TYPE_X>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

template <typename TYPE_X>
__aicore__ inline void MyFloor::KernelFloor<TYPE_X>::Compute(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_X> yLocal = outQueueY.AllocTensor<TYPE_X>();

    if constexpr (std::is_same_v<TYPE_X, float>) {
        AscendC::Floor(yLocal, xLocal, this->processDataNum);
    } else {
        AscendC::LocalTensor<float> tmpFloat = tmpBuf.Get<float>();
        AscendC::Cast(tmpFloat, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Floor(tmpFloat, tmpFloat, this->processDataNum);
        AscendC::Cast(yLocal, tmpFloat, AscendC::RoundMode::CAST_FLOOR, this->processDataNum);
    }

    outQueueY.EnQue(yLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename TYPE_X>
__aicore__ inline void MyFloor::KernelFloor<TYPE_X>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<TYPE_X> yLocal = outQueueY.DeQue<TYPE_X>();
    uint64_t copyDataNum = (progress == this->tileNum - 1) ? this->tailDataNumAligned : this->processDataNum;
    AscendC::DataCopy(yGm[progress * this->tileDataNum], yLocal, copyDataNum);
    outQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X>
__aicore__ inline void MyFloor::KernelFloor<TYPE_X>::Process()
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

} // namespace MyFloor

#endif // FLOOR_H