/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MY_RMS_NORM_KERNEL_H
#define MY_RMS_NORM_KERNEL_H

#include "kernel_operator.h"
#include "my_rms_norm_struct.h"

namespace MyRmsNormKernelNs {
using namespace AscendC;
using MyRmsNormTilingData = MyRmsNormNs::MyRmsNormTilingData;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class MyRmsNormKernel {
public:
    __aicore__ inline MyRmsNormKernel()
    {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, const MyRmsNormTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeOneRow(int64_t rowIdx);
    __aicore__ inline float ComputeReduceSum(LocalTensor<float>& xSqLocal, int64_t hiddenSize);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    TQue<QuePosition::VECIN, 1> weightQueue;
    TBuf<TPosition::VECCALC> xSqBuf;
    TBuf<TPosition::VECCALC> tmpBuf;

    GlobalTensor<T> xGlobal;
    GlobalTensor<T> weightGlobal;
    GlobalTensor<T> yGlobal;

    const MyRmsNormTilingData* tilingData = nullptr;
    int64_t hiddenSize = 0;
    int64_t tileSize = 0;
    int64_t tileNum = 1;
    float epsilon = 1e-6f;
    float invHiddenSize = 0.0f;
};

template <typename T>
__aicore__ inline void MyRmsNormKernel<T>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR y, GM_ADDR workspace, const MyRmsNormTilingData* data)
{
    tilingData = data;
    hiddenSize = data->hiddenSize;
    tileSize = data->tileSize;
    tileNum = data->tileNum;
    epsilon = data->epsilon;
    invHiddenSize = data->invHiddenSize;

    xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    weightGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
    yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    pipe.InitBuffer(xQueue, BUFFER_NUM, hiddenSize * sizeof(T));
    pipe.InitBuffer(yQueue, BUFFER_NUM, hiddenSize * sizeof(T));
    pipe.InitBuffer(weightQueue, 1, hiddenSize * sizeof(T));
    pipe.InitBuffer(xSqBuf, hiddenSize * sizeof(float));
    pipe.InitBuffer(tmpBuf, hiddenSize * sizeof(float));
}

template <typename T>
__aicore__ inline float MyRmsNormKernel<T>::ComputeReduceSum(LocalTensor<float>& xSqLocal, int64_t size)
{
    float sum = 0.0f;
    constexpr int64_t reduceAlignSize = 64;
    int64_t alignedSize = size / reduceAlignSize * reduceAlignSize;

    if (alignedSize > 0) {
        LocalTensor<float> reduceTmp = tmpBuf.Get<float>();
        ReduceSum<float>(reduceTmp, xSqLocal, reduceTmp, alignedSize);
        pipe_barrier(PIPE_V);
        sum = reduceTmp.GetValue(0);
    }

    for (int64_t i = alignedSize; i < size; i++) {
        sum += xSqLocal.GetValue(i);
    }

    return sum;
}

template <typename T>
__aicore__ inline void MyRmsNormKernel<T>::ComputeOneRow(int64_t rowIdx)
{
    auto xLocal = xQueue.AllocTensor<T>();
    auto weightLocal = weightQueue.AllocTensor<T>();
    auto yLocal = yQueue.AllocTensor<T>();
    auto xSqLocal = xSqBuf.Get<float>();
    auto tmpLocal = tmpBuf.Get<float>();

    DataCopy(xLocal, xGlobal[rowIdx * hiddenSize], hiddenSize);
    DataCopy(weightLocal, weightGlobal, hiddenSize);
    pipe_barrier(PIPE_ALL);

    // FP16 path
    if constexpr (std::is_same<T, half>::value) {
        // Step 1: Convert x to FP32 in tmpLocal
        Cast(tmpLocal, xLocal, RoundMode::CAST_NONE, hiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 2: Compute x^2 in xSqLocal
        Mul(xSqLocal, tmpLocal, tmpLocal, hiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 3: ReduceSum on xSqLocal (x^2)
        float sumSq = ComputeReduceSum(xSqLocal, hiddenSize);
        
        // Step 4: Compute normalization factor
        float meanSq = sumSq * invHiddenSize;
        float rmsVal = sqrt(meanSq + epsilon);
        float invRms = 1.0f / rmsVal;
        
        // Step 5: Normalize x in tmpLocal
        Muls(tmpLocal, tmpLocal, invRms, hiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 6: Convert weight to FP32 in xSqLocal (reuse buffer)
        Cast(xSqLocal, weightLocal, RoundMode::CAST_NONE, hiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 7: Multiply by weight
        Mul(tmpLocal, tmpLocal, xSqLocal, hiddenSize);
        pipe_barrier(PIPE_V);
    } else {
        // FP32 path - xLocal is already float type, use directly
        // Compute x^2
        Mul(xSqLocal, xLocal, xLocal, hiddenSize);
        pipe_barrier(PIPE_V);
        
        float sumSq = ComputeReduceSum(xSqLocal, hiddenSize);
        
        float meanSq = sumSq * invHiddenSize;
        float rmsVal = sqrt(meanSq + epsilon);
        float invRms = 1.0f / rmsVal;
        
        // Normalize and multiply by weight
        Muls(tmpLocal, xLocal, invRms, hiddenSize);
        pipe_barrier(PIPE_V);
        Mul(tmpLocal, tmpLocal, weightLocal, hiddenSize);
        pipe_barrier(PIPE_V);
    }

    // Convert result back to output type
    if constexpr (std::is_same<T, half>::value) {
        // FP16 output: cast float back to half
        Cast(yLocal, tmpLocal, RoundMode::CAST_ROUND, hiddenSize);
        pipe_barrier(PIPE_V);
    } else {
        // FP32 output: copy directly (both are float)
        DataCopy(yLocal, tmpLocal, hiddenSize);
        pipe_barrier(PIPE_V);
    }

    DataCopy(yGlobal[rowIdx * hiddenSize], yLocal, hiddenSize);
    pipe_barrier(PIPE_ALL);

    xQueue.FreeTensor(xLocal);
    yQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void MyRmsNormKernel<T>::Process()
{
    int64_t startRow = GetBlockIdx() * tilingData->rowsPerCore;
    int64_t endRow = startRow + tilingData->rowsPerCore;
    if (GetBlockIdx() == tilingData->usedCoreNum - 1) {
        endRow += tilingData->rowsTailCore;
    }

    for (int64_t row = startRow; row < endRow; ++row) {
        ComputeOneRow(row);
    }
}

} // namespace MyRmsNormKernelNs

#endif
