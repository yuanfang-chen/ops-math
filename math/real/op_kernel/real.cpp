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
 * \file real.cpp
 * \brief real kernel
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "real_tiling_def.h"

using namespace AscendC;

constexpr uint64_t COMPLEX32_MODE = 1UL;
constexpr uint64_t COMPLEX64_MODE = 2UL;
constexpr uint64_t FLOAT16_MODE = 4UL;
constexpr uint64_t FLOAT_MODE = 5UL;

constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t COEFFICIENT = 2;

// Helper function to extract real part from complex input
template <typename T>
__aicore__ inline void ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
{
#if (__CCE_AICORE__ >= 200)
    constexpr uint8_t GATHER_MASK_MODE_ONE = 1;
    GatherMaskParams params;
    uint64_t rsvdCnt = 0;
    uint32_t mask = count * COEFFICIENT;
    params.repeatTimes = 1;
    GatherMask(dst, src, GATHER_MASK_MODE_ONE, true, mask, params, rsvdCnt);
    PipeBarrier<PIPE_V>();
#else
    for (uint32_t i = 0; i < count; i++) {
        dst.SetValue(i, src.GetValue(i * COEFFICIENT));
    }
#endif
}

// Process complex numbers with tiling and double buffering
template <typename T>
__aicore__ inline void ProcessComplexTiling(GM_ADDR x, GM_ADDR y,
    const RealTilingData& tilingData, uint32_t blockOffset, uint32_t blockLength)
{
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer((__gm__ T*)x + blockOffset * COEFFICIENT, blockLength * COEFFICIENT);
    yGm.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength);

    uint32_t processTileLength = (tilingData.tileLength > 0 && tilingData.tileLength < blockLength) ?
        tilingData.tileLength : blockLength;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
    pipe.InitBuffer(inQueue, BUFFER_NUM, processTileLength * sizeof(T) * COEFFICIENT);
    pipe.InitBuffer(outQueue, BUFFER_NUM, processTileLength * sizeof(T));

    uint32_t remaining = blockLength;
    uint32_t currentOffset = 0;

    while (remaining > 0) {
        uint32_t currentTileLength = (remaining > processTileLength) ? processTileLength : remaining;
        uint32_t complexTileLength = currentTileLength * COEFFICIENT;

        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        DataCopy(xLocal, xGm[currentOffset * COEFFICIENT], complexTileLength);
        inQueue.EnQue(xLocal);

        LocalTensor<T> input = inQueue.DeQue<T>();
        LocalTensor<T> result = outQueue.AllocTensor<T>();
        ExtractRealPart(result, input, currentTileLength);
        outQueue.EnQue(result);
        inQueue.FreeTensor(input);

        LocalTensor<T> output = outQueue.DeQue<T>();
        DataCopy(yGm[currentOffset], output, currentTileLength);
        outQueue.FreeTensor(output);

        currentOffset += currentTileLength;
        remaining -= currentTileLength;
    }
}

// Process real numbers (identity operation)
template <typename T>
__aicore__ inline void ProcessRealIdentity(GM_ADDR x, GM_ADDR y, uint32_t blockOffset, uint32_t blockLength)
{
    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    xGm.SetGlobalBuffer((__gm__ T*)x + blockOffset, blockLength);
    yGm.SetGlobalBuffer((__gm__ T*)y + blockOffset, blockLength);

    TPipe pipe;
    TBuf<TPosition::VECCALC> ubBuf;
    pipe.InitBuffer(ubBuf, blockLength * sizeof(T));

    LocalTensor<T> xLocal = ubBuf.Get<T>();
    DataCopy(xLocal, xGm, blockLength);
    DataCopy(yGm, xLocal, blockLength);
}

// Process complex32 -> float16
__aicore__ inline void ProcessComplex32(GM_ADDR x, GM_ADDR y,
    const RealTilingData& tilingData, uint32_t blockIdx, uint32_t blockLength)
{
    uint32_t blockOffset = blockIdx * tilingData.formerLength;
    ProcessComplexTiling<half>(x, y, tilingData, blockOffset, blockLength);
}

// Process complex64 -> float32
__aicore__ inline void ProcessComplex64(GM_ADDR x, GM_ADDR y,
    const RealTilingData& tilingData, uint32_t blockIdx, uint32_t blockLength)
{
    uint32_t blockOffset = blockIdx * tilingData.formerLength;
    ProcessComplexTiling<float>(x, y, tilingData, blockOffset, blockLength);
}

// Process float16 -> float16 (identity)
__aicore__ inline void ProcessFloat16(GM_ADDR x, GM_ADDR y,
    const RealTilingData& tilingData, uint32_t blockIdx, uint32_t blockLength)
{
    uint32_t blockOffset = blockIdx * tilingData.formerLength;
    ProcessRealIdentity<half>(x, y, blockOffset, blockLength);
}

// Process float32 -> float32 (identity)
__aicore__ inline void ProcessFloat(GM_ADDR x, GM_ADDR y,
    const RealTilingData& tilingData, uint32_t blockIdx, uint32_t blockLength)
{
    uint32_t blockOffset = blockIdx * tilingData.formerLength;
    ProcessRealIdentity<float>(x, y, blockOffset, blockLength);
}

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RealTilingData);
    GET_TILING_DATA_WITH_STRUCT(RealTilingData, tilingData, tiling);

    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockLength = (blockIdx == tilingData.formerNum - 1) ?
        tilingData.tailLength : tilingData.formerLength;

    if (TILING_KEY_IS(COMPLEX32_MODE)) {
        ProcessComplex32(x, y, tilingData, blockIdx, blockLength);
    } else if (TILING_KEY_IS(COMPLEX64_MODE)) {
        ProcessComplex64(x, y, tilingData, blockIdx, blockLength);
    } else if (TILING_KEY_IS(FLOAT16_MODE)) {
        ProcessFloat16(x, y, tilingData, blockIdx, blockLength);
    } else if (TILING_KEY_IS(FLOAT_MODE)) {
        ProcessFloat(x, y, tilingData, blockIdx, blockLength);
    }
}
