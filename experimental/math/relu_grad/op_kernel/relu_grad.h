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
 * \file relu_grad.h
 * \brief
 */
#ifndef RELUGRAD_H
#define RELUGRAD_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "relu_grad_tiling_data.h"
#include "relu_grad_tiling_key.h"

namespace NsReluGrad {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelReluGrad {
public:
    __aicore__ inline KernelReluGrad(){};

    __aicore__ inline void Init(
        // GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
        GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops, const ReluGradTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueY;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueZ;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmp1, tmp2, tmp1_dy, tmp1_x, tmp1_z;
    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> yGm;
    AscendC::GlobalTensor<T> zGm;

    uint64_t coreDataNum;
    uint64_t tileNum;
    uint64_t tileDataNum;
    uint64_t tailDataNum;
    uint64_t processDataNum;
};

// template <typename TYPE_X, typename TYPE_Y>
template <typename T>
__aicore__ inline void KernelReluGrad<T>::Init(
    // GM_ADDR x, GM_ADDR y, uint64_t smallCoreDataNum, uint64_t bigCoreDataNum, uint64_t finalBigTileNum,
    GM_ADDR gradients, GM_ADDR features, GM_ADDR backprops, const ReluGradTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = tilingData->bigCoreDataNum * coreId;
    this->tileDataNum = tilingData->tileDataNum;
    if (coreId < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= (tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) * (coreId - tilingData->tailBlockNum);
    }
    xGm.SetGlobalBuffer((__gm__ T*)gradients + globalBufferIndex, this->coreDataNum);
    yGm.SetGlobalBuffer((__gm__ T*)features + globalBufferIndex, this->coreDataNum);
    zGm.SetGlobalBuffer((__gm__ T*)backprops + globalBufferIndex, this->coreDataNum);
    // pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(TYPE_X));
    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(inQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(T));
    if constexpr (std::is_same_v<T, float32_t> || std::is_same_v<T, float16_t>) {
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(float));
    }
    else if constexpr (std::is_same_v<T, uint8_t>) {
        pipe.InitBuffer(tmp1_dy, this->tileDataNum * sizeof(float16_t));
        pipe.InitBuffer(tmp1_x, this->tileDataNum * sizeof(float16_t));
        pipe.InitBuffer(tmp1_z, this->tileDataNum * sizeof(float16_t));
    } else {
	pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(T));
    }
    pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(uint8_t));
}

template <typename T>
__aicore__ inline void KernelReluGrad<T>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> dyLocal = inQueueX.AllocTensor<T>();	// gradient
    AscendC::LocalTensor<T> xLocal = inQueueY.AllocTensor<T>();		// feature
    AscendC::DataCopy(dyLocal, xGm[progress * this->tileDataNum], this->processDataNum);
    AscendC::DataCopy(xLocal, yGm[progress * this->tileDataNum], this->processDataNum);
    inQueueX.EnQue(dyLocal);
    inQueueY.EnQue(xLocal);
}

template <typename T>
__aicore__ inline void KernelReluGrad<T>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outQueueZ.DeQue<T>();
    AscendC::DataCopy(zGm[progress * this->tileDataNum], zLocal, this->processDataNum);
    outQueueZ.FreeTensor(zLocal);
}

template <typename T>
// __aicore__ inline void KernelSqrt<TYPE_X, TYPE_Y>::Compute(int32_t progress)
__aicore__ inline void KernelReluGrad<T>::Compute(int32_t progress)
{
    AscendC::LocalTensor<T> dyLocal = inQueueX.DeQue<T>();
    AscendC::LocalTensor<T> xLocal = inQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outQueueZ.AllocTensor<T>();
    LocalTensor<uint8_t> mask = tmp2.Get<uint8_t>();

    if constexpr (std::is_same_v<T, uint8_t>) {
        // AscendC::LocalTensor<float16_t> p1 = tmp1.Get<float16_t>();
        AscendC::LocalTensor<float16_t> p1 = tmp1_dy.Get<float16_t>();
        // AscendC::LocalTensor<float16_t> p2 = tmp1.Get<float16_t>()+this->processDataNum;
        AscendC::LocalTensor<float16_t> p2 = tmp1_x.Get<float16_t>();
        // AscendC::LocalTensor<float16_t> p3 = tmp1.Get<float16_t>()+2*(this->processDataNum);
        AscendC::LocalTensor<float16_t> p3 = tmp1_z.Get<float16_t>();
        AscendC::Cast(p1, dyLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(p2, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(p3, zLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        // AscendC::Sqrt(p1, p1, this->processDataNum);
        AscendC::CompareScalar(mask, p2, (float16_t)0.0f, CMPMODE::GT, this->processDataNum);
        // AscnedC::Select(p1, mask, dyLocal, (float16_t)0.0f, SELMODE::VSEL_SCALAR_TENSOR_MODE, this->processDataNum);
        AscendC::Select(p3, mask, p1, (float16_t)0.0f, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(zLocal, p3, AscendC::RoundMode::CAST_CEIL, this->processDataNum);
    } else if constexpr (std::is_same_v<T, float32_t> || std::is_same_v<T, float16_t>) {
	AscendC::LocalTensor<float> p1 = tmp1.Get<float>();
	AscendC::Cast(p1, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
	AscendC::CompareScalar(mask, p1, (float)0.0f, CMPMODE::GT, this->processDataNum);
	// AscendC::CompareScalar(mask, xLocal, (T)0.0f, CMPMODE::GT, this->processDataNum);
	AscendC::Select(zLocal, mask, dyLocal, (T)0.0f, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
    } else {
	CompareScalar(mask, xLocal, static_cast<T>(0), CMPMODE::GT, this->processDataNum);
	Select(zLocal, mask, dyLocal, (T)0.0f, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->processDataNum);
	//Select(zLocal, mask, dyLocal, (T)0.0f, SELMODE::VSEL_SCALAR_TENSOR_MODE, this->processDataNum);
    }

    outQueueZ.EnQue<T>(zLocal);
    inQueueX.FreeTensor(dyLocal);
    inQueueY.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void KernelReluGrad<T>::Process()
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

} // namespace MyReluGrad
#endif // RELUGRAD_H
