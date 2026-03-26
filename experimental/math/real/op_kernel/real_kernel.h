/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_kernel.h
 * \brief real kernel
 */

#ifndef CANN_CUSTOM_OPS_REAL_KERNEL_H
#define CANN_CUSTOM_OPS_REAL_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "real_tiling.h"

using namespace AscendC;

// Performance optimization: Enable DoubleBuffer for better pipeline efficiency
// Best Practice: 使能DoubleBuffer
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t COMPLEX_COEFFICIENT = 2;
constexpr int32_t DEPTH_NUM = 1;

namespace RealNs {

template <typename S, typename T>
class RealKernel
{
public:
    __aicore__ inline RealKernel() {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const RealTilingData* __restrict tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count);
    __aicore__ inline void ProcessRealIdentity();
    __aicore__ inline void ProcessComplexTiling();

private:
    // Performance optimization: TPipe as member variable to avoid re-initialization
    // Note: Created inside kernel class, not passed from external (avoids host/device function issues)
    TPipe pipe_;
    TQue<QuePosition::VECIN, DEPTH_NUM> inQueue;
    TQue<QuePosition::VECOUT, DEPTH_NUM> outQueue;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DEPTH_NUM> ioQueue;  // For pure copy
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    const RealTilingData* __restrict tilingDataInClass = nullptr;
    uint32_t blockIdx = 0;
    uint64_t blockLength = 0;     // uint64_t to prevent overflow for large tensors
    uint64_t blockOffset = 0;     // uint64_t to prevent overflow for large tensors
    uint32_t perOfCore = 0;       // Bounded by UB size, uint32_t is sufficient
    uint32_t loopOfCore = 0;      // Number of loops, uint32_t is sufficient
    uint32_t tailOfCore = 0;      // Bounded by UB size, uint32_t is sufficient
    uint64_t totalLength = 0;     // uint64_t to prevent overflow for large tensors
};

template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
{
#if (__CCE_AICORE__ >= 200)
    constexpr uint8_t GATHER_MASK_MODE_ONE = 1;
    GatherMaskParams params;
    uint64_t rsvdCnt = 0;
    uint32_t mask = count * COMPLEX_COEFFICIENT;
    params.repeatTimes = 1;
    GatherMask(dst, src, GATHER_MASK_MODE_ONE, true, mask, params, rsvdCnt);
    PipeBarrier<PIPE_V>();
#else
    for (uint32_t i = 0; i < count; i++) {
        dst.SetValue(i, src.GetValue(i * COMPLEX_COEFFICIENT));
    }
#endif
}

template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::Init(GM_ADDR x, GM_ADDR y, const RealTilingData* __restrict tilingData)
{
    tilingDataInClass = tilingData;
    blockIdx = GetBlockIdx();
    totalLength = tilingDataInClass->totalLength;

    // Performance optimization: 使用优化的tiling结构减少参数传递开销
    // Best Practice: 限制TilingData结构大小
    // Determine block parameters based on whether this is a tail core
    if (blockIdx < tilingDataInClass->usedCoreNum - 1) {
        // Non-tail core: use standard per-core parameters
        perOfCore = static_cast<uint32_t>(tilingDataInClass->perOfCore);
        loopOfCore = static_cast<uint32_t>(tilingDataInClass->loopOfCore);
        tailOfCore = static_cast<uint32_t>(tilingDataInClass->tailOfCore);
        // Calculate block length from per-core parameters
        blockLength = static_cast<uint64_t>(perOfCore) * (loopOfCore - 1) + tailOfCore;
        blockOffset = static_cast<uint64_t>(blockIdx) * blockLength;
    } else {
        // Tail core: use tail core length
        blockLength = static_cast<uint64_t>(tilingDataInClass->tailCoreLength);
        // For tail core, recalculate loop parameters based on tail core length
        uint32_t tailPerOfCore = static_cast<uint32_t>(tilingDataInClass->perOfCore);
        perOfCore = tailPerOfCore;
        loopOfCore = static_cast<uint32_t>((blockLength + tailPerOfCore - 1) / tailPerOfCore);
        tailOfCore = static_cast<uint32_t>(blockLength - tailPerOfCore * (loopOfCore - 1));
        // Calculate offset: all previous full cores * their block length
        uint64_t fullCoreLength = static_cast<uint64_t>(tilingDataInClass->perOfCore) *
            (tilingDataInClass->loopOfCore - 1) + tilingDataInClass->tailOfCore;
        blockOffset = static_cast<uint64_t>(blockIdx) * fullCoreLength;
    }

    if constexpr (IsSameType<S, T>::value) {
        xGm.SetGlobalBuffer((__gm__ S*)x + blockOffset, blockLength);
    } else {
        // Cast to uint64_t to prevent overflow when blockOffset > 2^31
        uint64_t complexOffset = blockOffset * COMPLEX_COEFFICIENT;
        uint64_t complexLength = static_cast<uint64_t>(blockLength) * COMPLEX_COEFFICIENT;
        xGm.SetGlobalBuffer((__gm__ T*)x + complexOffset, complexLength);
    }
    yGm.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength);
}

// Simple implementation without DoubleBuffer for correctness
template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ProcessComplexTiling()
{
    pipe_.InitBuffer(inQueue, BUFFER_NUM, perOfCore * sizeof(T) * COMPLEX_COEFFICIENT);
    pipe_.InitBuffer(outQueue, BUFFER_NUM, perOfCore * sizeof(T));

    uint64_t currentOffset = 0;  // uint64_t to prevent overflow for large tensors

    for (uint32_t loopIdx = 0; loopIdx < loopOfCore; loopIdx++) {
        uint32_t currentTileLength = (loopIdx < loopOfCore - 1) ? perOfCore : tailOfCore;
        uint32_t complexTileLength = currentTileLength * COMPLEX_COEFFICIENT;

        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        DataCopyExtParams copyParamsX{
            static_cast<uint16_t>(1), static_cast<uint32_t>(complexTileLength * sizeof(T)), static_cast<uint32_t>(0),
            static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm[currentOffset * COMPLEX_COEFFICIENT], copyParamsX, padParams);
        inQueue.EnQue(xLocal);

        LocalTensor<T> input = inQueue.DeQue<T>();
        LocalTensor<T> result = outQueue.AllocTensor<T>();
        ExtractRealPart(result, input, currentTileLength);
        outQueue.EnQue(result);
        inQueue.FreeTensor(input);

        LocalTensor<T> output = outQueue.DeQue<T>();
        DataCopyExtParams copyParamsY{
            static_cast<uint16_t>(1), static_cast<uint32_t>(currentTileLength * sizeof(T)), static_cast<uint32_t>(0),
            static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPad(yGm[currentOffset], output, copyParamsY);
        outQueue.FreeTensor(output);

        currentOffset += currentTileLength;
    }
}

// Simple implementation without DoubleBuffer for correctness
// Best Practice: 纯搬运类算子VECIN和VECOUT建议复用
template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ProcessRealIdentity()
{
    pipe_.InitBuffer(ioQueue, BUFFER_NUM, perOfCore * sizeof(T));

    uint64_t currentOffset = 0;  // uint64_t to prevent overflow for large tensors

    for (uint32_t loopIdx = 0; loopIdx < loopOfCore; loopIdx++) {
        uint32_t currentTileLength = (loopIdx < loopOfCore - 1) ? perOfCore : tailOfCore;

        LocalTensor<T> localTensor = ioQueue.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(1), static_cast<uint32_t>(currentTileLength * sizeof(T)), static_cast<uint32_t>(0),
            static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        // Copy from xGm to local
        DataCopyPad(localTensor, xGm[currentOffset], copyParams, padParams);
        ioQueue.EnQue(localTensor);

        // Dequeue and copy to yGm (pure copy, no transformation)
        localTensor = ioQueue.DeQue<T>();
        DataCopyPad(yGm[currentOffset], localTensor, copyParams);
        ioQueue.FreeTensor(localTensor);

        currentOffset += currentTileLength;
    }
}

template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::Process()
{
    if constexpr (IsSameType<S, T>::value) {
        ProcessRealIdentity();
    } else {
        ProcessComplexTiling();
    }
}

} // namespace RealNs

#endif // CANN_CUSTOM_OPS_REAL_KERNEL_H
