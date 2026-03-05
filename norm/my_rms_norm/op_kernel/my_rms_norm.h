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
    __aicore__ inline void ComputeOneRowSplit(int64_t rowIdx);
    __aicore__ inline float ComputeReduceSum(LocalTensor<float>& xSqLocal, int64_t size);
    __aicore__ inline int64_t GetAlignedSize(int64_t size);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> xQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> yQueue;
    TQue<QuePosition::VECIN, 1> weightQueue;
    TBuf<TPosition::VECCALC> xSqBuf;
    TBuf<TPosition::VECCALC> tmpBuf;
    TBuf<TPosition::VECCALC> reduceBuf;  // Dedicated buffer for ReduceSum

    GlobalTensor<T> xGlobal;
    GlobalTensor<T> weightGlobal;
    GlobalTensor<T> yGlobal;

    const MyRmsNormTilingData* tilingData = nullptr;
    int64_t hiddenSize = 0;
    int64_t tileSize = 0;
    int64_t tileNum = 1;
    int64_t alignedTileSize = 0;
    float epsilon = 1e-6f;
    float invHiddenSize = 0.0f;
    uint32_t schMode = 0;
};

template <typename T>
__aicore__ inline int64_t MyRmsNormKernel<T>::GetAlignedSize(int64_t size)
{
    constexpr int64_t ALIGN_SIZE = 32 / sizeof(T);
    return (size + ALIGN_SIZE - 1) / ALIGN_SIZE * ALIGN_SIZE;
}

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
    schMode = data->schMode;

    xGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    weightGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(weight));
    yGlobal.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    // Calculate aligned size for buffer allocation (32-byte alignment)
    int64_t alignedHiddenSize = GetAlignedSize(hiddenSize);
    alignedTileSize = GetAlignedSize(tileSize);
    
    // For split mode, use smaller buffer size based on tileSize
    int64_t bufSize = (schMode == 1) ? alignedTileSize : alignedHiddenSize;
    
    pipe.InitBuffer(xQueue, BUFFER_NUM, bufSize * sizeof(T));
    pipe.InitBuffer(yQueue, BUFFER_NUM, bufSize * sizeof(T));
    pipe.InitBuffer(weightQueue, 1, bufSize * sizeof(T));
    pipe.InitBuffer(xSqBuf, bufSize * sizeof(float));
    pipe.InitBuffer(tmpBuf, bufSize * sizeof(float));
    pipe.InitBuffer(reduceBuf, bufSize * sizeof(float));  // For ReduceSum
}

template <typename T>
__aicore__ inline float MyRmsNormKernel<T>::ComputeReduceSum(LocalTensor<float>& xSqLocal, int64_t size)
{
    float sum = 0.0f;
    constexpr int64_t reduceAlignSize = 64;
    int64_t alignedSize = size / reduceAlignSize * reduceAlignSize;

    if (alignedSize > 0) {
        LocalTensor<float> reduceTmp = reduceBuf.Get<float>();  // Use dedicated buffer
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
    int64_t alignedHiddenSize = GetAlignedSize(hiddenSize);
    
    auto xLocal = xQueue.AllocTensor<T>();
    auto weightLocal = weightQueue.AllocTensor<T>();
    auto yLocal = yQueue.AllocTensor<T>();
    auto xSqLocal = xSqBuf.Get<float>();
    auto tmpLocal = tmpBuf.Get<float>();

    // Copy data using standard DataCopy - hiddenSize is typically 32-byte aligned
    DataCopy(xLocal, xGlobal[rowIdx * hiddenSize], alignedHiddenSize);
    DataCopy(weightLocal, weightGlobal, alignedHiddenSize);
    pipe_barrier(PIPE_ALL);

    // FP16 path
    if constexpr (std::is_same<T, half>::value) {
        // Step 1: Convert x to FP32 in tmpLocal
        Cast(tmpLocal, xLocal, RoundMode::CAST_NONE, alignedHiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 2: Compute x^2 in xSqLocal
        Mul(xSqLocal, tmpLocal, tmpLocal, alignedHiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 3: ReduceSum on x^2 (xSqLocal)
        float sumSq = ComputeReduceSum(xSqLocal, hiddenSize);  // Use original hiddenSize for reduction
        
        // Step 4: Compute normalization factor
        float meanSq = sumSq * invHiddenSize;
        float rmsVal = sqrt(meanSq + epsilon);
        float invRms = 1.0f / rmsVal;
        
        // Step 5: Normalize x in tmpLocal
        Muls(tmpLocal, tmpLocal, invRms, alignedHiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 6: Convert weight to FP32 in xSqLocal (reuse buffer)
        Cast(xSqLocal, weightLocal, RoundMode::CAST_NONE, alignedHiddenSize);
        pipe_barrier(PIPE_V);
        
        // Step 7: Multiply by weight
        Mul(tmpLocal, tmpLocal, xSqLocal, alignedHiddenSize);
        pipe_barrier(PIPE_V);
    } else {
        // FP32 path - xLocal is already float type, use directly
        // Compute x^2
        Mul(xSqLocal, xLocal, xLocal, alignedHiddenSize);
        pipe_barrier(PIPE_V);
        
        float sumSq = ComputeReduceSum(xSqLocal, hiddenSize);
        
        float meanSq = sumSq * invHiddenSize;
        float rmsVal = sqrt(meanSq + epsilon);
        float invRms = 1.0f / rmsVal;
        
        // Normalize and multiply by weight
        Muls(tmpLocal, xLocal, invRms, alignedHiddenSize);
        pipe_barrier(PIPE_V);
        Mul(tmpLocal, tmpLocal, weightLocal, alignedHiddenSize);
        pipe_barrier(PIPE_V);
    }

    // Convert result back to output type
    if constexpr (std::is_same<T, half>::value) {
        // FP16 output: cast float back to half
        Cast(yLocal, tmpLocal, RoundMode::CAST_ROUND, alignedHiddenSize);
        pipe_barrier(PIPE_V);
    } else {
        // FP32 output: copy directly (both are float)
        DataCopy(yLocal, tmpLocal, alignedHiddenSize);
        pipe_barrier(PIPE_V);
    }

    DataCopy(yGlobal[rowIdx * hiddenSize], yLocal, alignedHiddenSize);
    pipe_barrier(PIPE_ALL);

    xQueue.FreeTensor(xLocal);
    yQueue.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void MyRmsNormKernel<T>::ComputeOneRowSplit(int64_t rowIdx)
{
    // H-axis split mode: two-pass approach
    // First pass: compute inv_rms by accumulating sum over all tiles
    // Second pass: compute output y using the computed inv_rms
    
    int64_t alignedTile = alignedTileSize;
    float totalSumSq = 0.0f;
    
    // Load weight once (will be reused in second pass)
    auto weightLocal = weightQueue.AllocTensor<T>();
    DataCopy(weightLocal, weightGlobal, alignedTileSize);
    pipe_barrier(PIPE_ALL);
    
    // ========================
    // First pass: Compute inv_rms
    // ========================
    for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
        int64_t offset = tileIdx * tileSize;
        int64_t curTileSize = (tileIdx == tileNum - 1) ? (hiddenSize - offset) : tileSize;
        int64_t alignedCurSize = GetAlignedSize(curTileSize);
        
        auto xLocal = xQueue.AllocTensor<T>();
        auto xSqLocal = xSqBuf.Get<float>();
        auto tmpLocal = tmpBuf.Get<float>();
        
        // Copy tile data
        DataCopy(xLocal, xGlobal[rowIdx * hiddenSize + offset], alignedCurSize);
        pipe_barrier(PIPE_ALL);
        
        // FP16 path
        if constexpr (std::is_same<T, half>::value) {
            // Convert x to FP32
            Cast(tmpLocal, xLocal, RoundMode::CAST_NONE, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Compute x^2
            Mul(xSqLocal, tmpLocal, tmpLocal, alignedCurSize);
            pipe_barrier(PIPE_V);
        } else {
            // FP32 path
            Mul(xSqLocal, xLocal, xLocal, alignedCurSize);
            pipe_barrier(PIPE_V);
        }
        
        // ReduceSum on this tile
        float tileSumSq = ComputeReduceSum(xSqLocal, curTileSize);
        totalSumSq += tileSumSq;
        
        xQueue.FreeTensor(xLocal);
    }
    
    // Compute inv_rms from total sum
    float meanSq = totalSumSq * invHiddenSize;
    float rmsVal = sqrt(meanSq + epsilon);
    float invRms = 1.0f / rmsVal;
    
    // ========================
    // Second pass: Compute output
    // ========================
    for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
        int64_t offset = tileIdx * tileSize;
        int64_t curTileSize = (tileIdx == tileNum - 1) ? (hiddenSize - offset) : tileSize;
        int64_t alignedCurSize = GetAlignedSize(curTileSize);
        
        auto xLocal = xQueue.AllocTensor<T>();
        auto yLocal = yQueue.AllocTensor<T>();
        auto xSqLocal = xSqBuf.Get<float>();
        auto tmpLocal = tmpBuf.Get<float>();
        
        // Copy tile data
        DataCopy(xLocal, xGlobal[rowIdx * hiddenSize + offset], alignedCurSize);
        
        // Get corresponding weight tile
        auto weightTile = weightQueue.AllocTensor<T>();
        DataCopy(weightTile, weightGlobal[offset], alignedCurSize);
        pipe_barrier(PIPE_ALL);
        
        // FP16 path
        if constexpr (std::is_same<T, half>::value) {
            // Convert x to FP32
            Cast(tmpLocal, xLocal, RoundMode::CAST_NONE, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Normalize with invRms
            Muls(tmpLocal, tmpLocal, invRms, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Convert weight to FP32
            Cast(xSqLocal, weightTile, RoundMode::CAST_NONE, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Multiply by weight
            Mul(tmpLocal, tmpLocal, xSqLocal, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Cast back to FP16
            Cast(yLocal, tmpLocal, RoundMode::CAST_ROUND, alignedCurSize);
            pipe_barrier(PIPE_V);
        } else {
            // FP32 path
            // Normalize with invRms
            Muls(tmpLocal, xLocal, invRms, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Multiply by weight
            Mul(tmpLocal, tmpLocal, weightTile, alignedCurSize);
            pipe_barrier(PIPE_V);
            
            // Copy to output
            DataCopy(yLocal, tmpLocal, alignedCurSize);
            pipe_barrier(PIPE_V);
        }
        
        // Copy output to global memory
        DataCopy(yGlobal[rowIdx * hiddenSize + offset], yLocal, alignedCurSize);
        pipe_barrier(PIPE_ALL);
        
        xQueue.FreeTensor(xLocal);
        yQueue.FreeTensor(yLocal);
        weightQueue.FreeTensor(weightTile);
    }
    
    weightQueue.FreeTensor(weightLocal);
}

template <typename T>
__aicore__ inline void MyRmsNormKernel<T>::Process()
{
    int64_t startRow = GetBlockIdx() * tilingData->rowsPerCore;
    int64_t endRow = startRow + tilingData->rowsPerCore;
    if (GetBlockIdx() == tilingData->usedCoreNum - 1) {
        endRow += tilingData->rowsTailCore;
    }

    if (schMode == 1) {
        // H-axis split mode
        for (int64_t row = startRow; row < endRow; ++row) {
            ComputeOneRowSplit(row);
        }
    } else {
        // Normal mode
        for (int64_t row = startRow; row < endRow; ++row) {
            ComputeOneRow(row);
        }
    }
}

} // namespace MyRmsNormKernelNs

#endif
