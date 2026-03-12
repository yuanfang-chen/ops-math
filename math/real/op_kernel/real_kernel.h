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

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t COMPLEX_COEFFICIENT = 2;
constexpr int32_t DEPTH_NUM = 1;

namespace RealNs {

template <typename S, typename T>
class RealKernel
{
public:
    __aicore__ inline RealKernel() {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const RealTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessRealIdentity();
    __aicore__ inline void ProcessComplexTiling();

private:
    TPipe* pipe_;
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
__aicore__ inline void RealKernel<S, T>::Init(GM_ADDR x, GM_ADDR y, const RealTilingData* __restrict tilingData, TPipe* pipeIn)
{
    tilingDataInClass = tilingData;
    pipe_ = pipeIn;
    blockIdx = GetBlockIdx();
    totalLength = tilingDataInClass->totalLength;

    // Determine block parameters based on whether this is a tail core
    if (blockIdx < tilingDataInClass->usedCoreNum - 1) {
        // Non-tail core
        blockLength = static_cast<uint64_t>(tilingDataInClass->numOfPerCore);
        perOfCore = static_cast<uint32_t>(tilingDataInClass->perOfPerCore);
        loopOfCore = static_cast<uint32_t>(tilingDataInClass->loopOfPerCore);
        tailOfCore = static_cast<uint32_t>(tilingDataInClass->tailOfPerCore);
        blockOffset = static_cast<uint64_t>(blockIdx) * blockLength;
    } else {
        // Tail core
        blockLength = static_cast<uint64_t>(tilingDataInClass->numOfTailCore);
        perOfCore = static_cast<uint32_t>(tilingDataInClass->perOfTailCore);
        loopOfCore = static_cast<uint32_t>(tilingDataInClass->loopOfTailCore);
        tailOfCore = static_cast<uint32_t>(tilingDataInClass->tailOfTailCore);
        blockOffset = static_cast<uint64_t>(blockIdx) * static_cast<uint64_t>(tilingDataInClass->numOfPerCore);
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

template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ProcessComplexTiling()
{
    // 优化：直接在 DataCopy 时提取实部，不复制虚部数据
    // GM中 complex: [R0,I0,R1,I1,R2,I2,...] (交错存储)
    // 使用 srcStride=2 跳过虚部，直接提取实部
    // UB占用: 1× output buffer × 2缓冲 = 2倍系数

    pipe_->InitBuffer(outQueue, BUFFER_NUM, perOfCore * sizeof(T));

    uint64_t currentOffset = 0;

    for (uint32_t loopIdx = 0; loopIdx < loopOfCore; loopIdx++) {
        uint32_t currentTileLength = (loopIdx < loopOfCore - 1) ? perOfCore : tailOfCore;

        LocalTensor<T> result = outQueue.AllocTensor<T>();
        // GM->UB: 使用 srcStride 跳过虚部，只拷贝实部
        // Complex GM: [R0,I0,R1,I1,R2,I2,...] 交错存储
        // srcStride = 2 * sizeof(T): 每个实部相隔 2 个 T 的距离
        DataCopyExtParams inParams{
            static_cast<uint16_t>(1),                           // blockCount
            static_cast<uint32_t>(currentTileLength * sizeof(T)), // blockLen
            static_cast<uint32_t>(2 * sizeof(T)),              // srcStride: 跳过虚部
            static_cast<uint32_t>(0),                          // dstStride: 0=连续存储
            static_cast<uint32_t>(0)};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(result, xGm[currentOffset * COMPLEX_COEFFICIENT], inParams, padParams);
        outQueue.EnQue(result);

        LocalTensor<T> output = outQueue.DeQue<T>();
        // UB->GM: 连续写入实数数据，无需stride
        DataCopyExtParams outParams{
            static_cast<uint16_t>(1),
            static_cast<uint32_t>(currentTileLength * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>(0)};
        DataCopyPad(yGm[currentOffset], output, outParams);
        outQueue.FreeTensor(output);

        currentOffset += currentTileLength;
    }
}

template <typename S, typename T>
__aicore__ inline void RealKernel<S, T>::ProcessRealIdentity()
{
    pipe_->InitBuffer(ioQueue, BUFFER_NUM, perOfCore * sizeof(T));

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
