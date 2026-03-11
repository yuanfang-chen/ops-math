/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CANN_CUSTOM_OPS_REAL_KERNEL_H
#define CANN_CUSTOM_OPS_REAL_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t COMPLEX_COEFFICIENT = 2;

namespace RealNs {

template <typename T>
class RealKernel
{
public:
    __aicore__ inline RealKernel() {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const RealTilingData* __restrict tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count);
    __aicore__ inline void ProcessRealIdentity();
    __aicore__ inline void ProcessComplexTiling();

private:
    TPipe* pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    const RealTilingData* __restrict tilingDataInClass = nullptr;
    uint32_t blockIdx = 0;
    uint32_t blockLength = 0;
    uint32_t blockOffset = 0;
    uint32_t perOfCore = 0;
    uint32_t loopOfCore = 0;
    uint32_t tailOfCore = 0;
    uint32_t totalLength = 0;
};

template <typename T>
__aicore__ inline void RealKernel<T>::ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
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

template <typename T>
__aicore__ inline void RealKernel<T>::Init(GM_ADDR x, GM_ADDR y, const RealTilingData* __restrict tilingData, TPipe* pipeIn)
{
    tilingDataInClass = tilingData;
    pipe_ = pipeIn;
    blockIdx = GetBlockIdx();
    totalLength = tilingDataInClass->get_totalLength();

    // Determine block parameters based on whether this is a tail core
    if (blockIdx < tilingDataInClass->get_usedCoreNum() - 1) {
        // Non-tail core
        blockLength = tilingDataInClass->get_numOfPerCore();
        perOfCore = tilingDataInClass->get_perOfPerCore();
        loopOfCore = tilingDataInClass->get_loopOfPerCore();
        tailOfCore = tilingDataInClass->get_tailOfPerCore();
        blockOffset = blockIdx * blockLength;
    } else {
        // Tail core
        blockLength = tilingDataInClass->get_numOfTailCore();
        perOfCore = tilingDataInClass->get_perOfTailCore();
        loopOfCore = tilingDataInClass->get_loopOfTailCore();
        tailOfCore = tilingDataInClass->get_tailOfTailCore();
        blockOffset = blockIdx * tilingDataInClass->get_numOfPerCore();
    }

    // For complex types (COMPLEX32_MODE=1, COMPLEX64_MODE=2), input has 2x elements
    // For real types (FLOAT16_MODE=4, FLOAT_MODE=5), input is same as output
    int64_t tilingKey = tilingDataInClass->get_tilingKey();
    uint32_t inputLength = (tilingKey == 1 || tilingKey == 2) ? (totalLength * COMPLEX_COEFFICIENT) : totalLength;
    xGm.SetGlobalBuffer((__gm__ T*)x, inputLength);
    yGm.SetGlobalBuffer((__gm__ T*)y, totalLength);
}

template <typename T>
__aicore__ inline void RealKernel<T>::ProcessComplexTiling()
{
    pipe_->InitBuffer(inQueue, BUFFER_NUM, perOfCore * sizeof(T) * COMPLEX_COEFFICIENT);
    pipe_->InitBuffer(outQueue, BUFFER_NUM, perOfCore * sizeof(T));

    uint32_t currentOffset = 0;

    for (uint32_t loopIdx = 0; loopIdx < loopOfCore; loopIdx++) {
        uint32_t currentTileLength = (loopIdx < loopOfCore - 1) ? perOfCore : tailOfCore;
        uint32_t complexTileLength = currentTileLength * COMPLEX_COEFFICIENT;

        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        DataCopy(xLocal, xGm[blockOffset * COMPLEX_COEFFICIENT + currentOffset * COMPLEX_COEFFICIENT], complexTileLength);
        inQueue.EnQue(xLocal);

        LocalTensor<T> input = inQueue.DeQue<T>();
        LocalTensor<T> result = outQueue.AllocTensor<T>();
        ExtractRealPart(result, input, currentTileLength);
        outQueue.EnQue(result);
        inQueue.FreeTensor(input);

        LocalTensor<T> output = outQueue.DeQue<T>();
        DataCopy(yGm[blockOffset + currentOffset], output, currentTileLength);
        outQueue.FreeTensor(output);

        currentOffset += currentTileLength;
    }
}

template <typename T>
__aicore__ inline void RealKernel<T>::ProcessRealIdentity()
{
    TBuf<TPosition::VECCALC> ubBuf;
    pipe_->InitBuffer(ubBuf, blockLength * sizeof(T));

    LocalTensor<T> xLocal = ubBuf.Get<T>();
    DataCopy(xLocal, xGm[blockOffset], blockLength);
    DataCopy(yGm[blockOffset], xLocal, blockLength);
}

template <typename T>
__aicore__ inline void RealKernel<T>::Process()
{
    ProcessComplexTiling();
}

// Specialization for real types (identity operation)
template <>
__aicore__ inline void RealKernel<half>::Process()
{
    ProcessRealIdentity();
}

template <>
__aicore__ inline void RealKernel<float>::Process()
{
    ProcessRealIdentity();
}

} // namespace RealNs

#endif // CANN_CUSTOM_OPS_REAL_KERNEL_H
