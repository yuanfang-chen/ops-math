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

template <typename TYPE_X>
class KernelFloor {
public:
    __aicore__ inline KernelFloor(){};

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        uint64_t finalSmallTileNum, uint64_t tileDataNum, uint64_t smallTailDataNum, uint64_t bigTailDataNum,
        uint64_t tailBlockNum);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeCore(
        int32_t progress,
        uint64_t currentDataNum,
        AscendC::LocalTensor<TYPE_X>& xLocal,
        AscendC::LocalTensor<float>* tmpFloatPtr
    );

private:
    AscendC::TPipe pipe;

    AscendC::TBuf<AscendC::QuePosition::VECCALC> mainBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf;

    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> yGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;

    AscendC::LocalTensor<TYPE_X> xLocal_;
    AscendC::LocalTensor<float> tmpFloat_;
};

template <typename TYPE_X>
__aicore__ inline void KernelFloor<TYPE_X>::Init(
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

    pipe.InitBuffer(mainBuf, this->tileDataNum * sizeof(TYPE_X));
    xLocal_ = mainBuf.Get<TYPE_X>();

    if constexpr (!std::is_same_v<TYPE_X, float>) {
        pipe.InitBuffer(tmpBuf, this->tileDataNum * sizeof(float));
        tmpFloat_ = tmpBuf.Get<float>();
    }
}

template <typename TYPE_X>
__aicore__ inline void KernelFloor<TYPE_X>::ComputeCore(
    int32_t progress,
    uint64_t currentDataNum,
    AscendC::LocalTensor<TYPE_X>& xLocal,
    AscendC::LocalTensor<float>* tmpFloatPtr)
{
    // 搬入
    AscendC::DataCopy(xLocal, xGm[progress * this->tileDataNum], currentDataNum);
    AscendC::PipeBarrier<PIPE_ALL>();

    // 计算
    if constexpr (std::is_same_v<TYPE_X, float>) {
        AscendC::Floor(xLocal, xLocal, currentDataNum);
    } else {
        AscendC::LocalTensor<float>& tmpFloat = *tmpFloatPtr;
        AscendC::Cast(tmpFloat, xLocal, AscendC::RoundMode::CAST_NONE, currentDataNum);
        AscendC::Floor(tmpFloat, tmpFloat, currentDataNum);
        AscendC::Cast(xLocal, tmpFloat, AscendC::RoundMode::CAST_FLOOR, currentDataNum);
    }
    AscendC::PipeBarrier<PIPE_ALL>();

    // 搬出
    AscendC::DataCopy(yGm[progress * this->tileDataNum], xLocal, currentDataNum);
    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename TYPE_X>
__aicore__ inline void KernelFloor<TYPE_X>::Process()
{
    int32_t loopCount = static_cast<int32_t>(this->tileNum);
    
    for (int32_t i = 0; i < loopCount - 1; ++i) {
        ComputeCore(i, this->tileDataNum, xLocal_, &tmpFloat_);
    }
    
    ComputeCore(loopCount - 1, this->tailDataNum, xLocal_, &tmpFloat_);
    
}

} // namespace MyFloor

#endif // FLOOR_H