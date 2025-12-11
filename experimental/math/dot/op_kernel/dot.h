/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file dot.h
 * \brief
*/
#ifndef DOT_H
#define DOT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "dot_tiling_data.h"
#include "dot_tiling_key.h"

namespace NsDot {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Dot {
public:
    __aicore__ inline Dot(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const DotTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress, AscendC::LocalTensor<T> tmpTensor0);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;
    TBuf<TPosition::VECCALC> tmpBuf0;
    TBuf<TPosition::VECCALC> tmpBuf1;
    int64_t blockLength_ = 0;
    int64_t tileNum_ = 0;
    uint32_t tileLength_ = 0;
};

template <typename T>
__aicore__ inline void Dot<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const DotTilingData* tilingData)
{
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        blockLength_ = tilingData->totalLength / AscendC::GetBlockNum();
        tileNum_ = tilingData->tileNum;
        tileLength_ = blockLength_ / tileNum_ / BUFFER_NUM;
        inputGMX.SetGlobalBuffer((__gm__ T*)x + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
        inputGMY.SetGlobalBuffer((__gm__ T*)y + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
        outputGMZ.SetGlobalBuffer((__gm__ T*)z + blockLength_ * AscendC::GetBlockIdx(), blockLength_);
        pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileLength_ * sizeof(T));
        pipe.InitBuffer(inputQueueY, BUFFER_NUM, this->tileLength_ * sizeof(T));
        pipe.InitBuffer(outputQueueZ, BUFFER_NUM, this->tileLength_ * sizeof(T));

        pipe.InitBuffer(tmpBuf0, this->tileLength_ * sizeof(T));
        pipe.InitBuffer(tmpBuf1, this->tileLength_ * sizeof(T));
    }

template <typename T>
__aicore__ inline void Dot<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    AscendC::DataCopy(xLocal, inputGMX[progress * this->tileLength_], this->tileLength_);
    AscendC::DataCopy(yLocal, inputGMY[progress * this->tileLength_], this->tileLength_);
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T>
__aicore__ inline void Dot<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    AscendC::DataCopy(outputGMZ[0], zLocal, this->tileLength_);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T>
__aicore__ inline void Dot<T>::Compute(int32_t progress, AscendC::LocalTensor<T> tmpTensor0)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    AscendC::LocalTensor<T> tmpTensor1 = tmpBuf1.Get<T>();
    AscendC::Mul(xLocal, xLocal, yLocal, this->tileLength_);
    AscendC::Duplicate(zLocal, T(0.0f), this->tileLength_);
    AscendC::ReduceSum(zLocal, xLocal, tmpTensor1, this->tileLength_);
    AscendC::Add(zLocal, tmpTensor0, zLocal, this->tileLength_);
    AscendC::DataCopy(tmpTensor0, zLocal, this->tileLength_);
    outputQueueZ.EnQue<T>(zLocal);
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void Dot<T>::Process()
{
    int32_t loopCount = this->tileNum_ * BUFFER_NUM;
    AscendC::LocalTensor<T> tmpTensor0 = tmpBuf0.Get<T>();
    AscendC::Duplicate(tmpTensor0, T(0.0f), this->tileLength_);
    for (int32_t i = 0; i < loopCount; i++) {
        CopyIn(i);
        Compute(i,tmpTensor0);
        CopyOut(i);
    }
}

} // namespace NsDot
#endif // Dot_H