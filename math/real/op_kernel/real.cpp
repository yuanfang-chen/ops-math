/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file real.cpp
 * \brief Real operator kernel implementation for Ascend910B
 * y = real(x)
 * For complex input: extracts real part
 * For real input: identity operation
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "real_tiling_def.h"

using namespace AscendC;

constexpr uint64_t COMPLEX32_MODE = 1UL;
constexpr uint64_t COMPLEX64_MODE = 2UL;
constexpr uint64_t FLOAT16_MODE = 4UL;
constexpr uint64_t FLOAT_MODE = 5UL;

constexpr int32_t BUFFER_NUM = 2;  // Double buffer
constexpr int32_t COEFFICIENT = 2;  // Complex number has 2 components (real, imag)

// Helper function to extract real part from complex input
template <typename T>
__aicore__ inline void ExtractRealPart(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
{
#if (__CCE_AICORE__ >= 200)
    // For Ascend910B: use GatherMask to extract every other element (real parts)
    constexpr uint8_t GATHER_MASK_MODE_ONE = 1;
    GatherMaskParams params;
    uint64_t rsvdCnt = 0;
    uint32_t mask = count * COEFFICIENT;  // Complex elements count
    params.repeatTimes = 1;
    // Mode 1 extracts elements at positions 0, 2, 4, ... (real parts)
    GatherMask(dst, src, GATHER_MASK_MODE_ONE, true, mask, params, rsvdCnt);
    PipeBarrier<PIPE_V>();
#else
    // For Ascend910: fallback to simple loop
    for (uint32_t i = 0; i < count; i++) {
        dst.SetValue(i, src.GetValue(i * COEFFICIENT));
    }
#endif
}

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RealTilingData);
    GET_TILING_DATA_WITH_STRUCT(RealTilingData, tilingData, tiling);

    // Get block info
    uint32_t blockIdx = GetBlockIdx();
    uint32_t blockLength = (blockIdx == tilingData.formerNum - 1) ?
        tilingData.tailLength : tilingData.formerLength;
    uint32_t blockOffset = blockIdx * tilingData.formerLength;

    if (TILING_KEY_IS(COMPLEX32_MODE)) {
        // complex32 -> float16: extract real part
        // Input: [real0, imag0, real1, imag1, ...] as float16 pairs
        // Output: [real0, real1, ...] as float16
        GlobalTensor<half> xGm;
        GlobalTensor<half> yGm;
        xGm.SetGlobalBuffer((__gm__ half*)x + blockOffset * COEFFICIENT, blockLength * COEFFICIENT);
        yGm.SetGlobalBuffer((__gm__ half*)y + blockOffset, blockLength);

        uint32_t processTileLength = (tilingData.tileLength > 0 && tilingData.tileLength < blockLength) ?
            tilingData.tileLength : blockLength;

        TPipe pipe;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
        pipe.InitBuffer(inQueue, BUFFER_NUM, processTileLength * sizeof(half) * COEFFICIENT);
        pipe.InitBuffer(outQueue, BUFFER_NUM, processTileLength * sizeof(half));

        // Process in tiles
        uint32_t remaining = blockLength;
        uint32_t currentOffset = 0;

        while (remaining > 0) {
            uint32_t currentTileLength = (remaining > processTileLength) ? processTileLength : remaining;
            uint32_t complexTileLength = currentTileLength * COEFFICIENT;

            LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
            DataCopy(xLocal, xGm[currentOffset * COEFFICIENT], complexTileLength);
            inQueue.EnQue(xLocal);

            LocalTensor<half> input = inQueue.DeQue<half>();
            LocalTensor<half> result = outQueue.AllocTensor<half>();

            ExtractRealPart(result, input, currentTileLength);

            outQueue.EnQue(result);
            inQueue.FreeTensor(input);

            LocalTensor<half> output = outQueue.DeQue<half>();
            DataCopy(yGm[currentOffset], output, currentTileLength);
            outQueue.FreeTensor(output);

            currentOffset += currentTileLength;
            remaining -= currentTileLength;
        }

    } else if (TILING_KEY_IS(COMPLEX64_MODE)) {
        // complex64 -> float32: extract real part
        // Input: [real0, imag0, real1, imag1, ...] as float32 pairs
        // Output: [real0, real1, ...] as float32
        GlobalTensor<float> xGm;
        GlobalTensor<float> yGm;
        xGm.SetGlobalBuffer((__gm__ float*)x + blockOffset * COEFFICIENT, blockLength * COEFFICIENT);
        yGm.SetGlobalBuffer((__gm__ float*)y + blockOffset, blockLength);

        uint32_t processTileLength = (tilingData.tileLength > 0 && tilingData.tileLength < blockLength) ?
            tilingData.tileLength : blockLength;

        TPipe pipe;
        TQue<QuePosition::VECIN, BUFFER_NUM> inQueue;
        TQue<QuePosition::VECOUT, BUFFER_NUM> outQueue;
        pipe.InitBuffer(inQueue, BUFFER_NUM, processTileLength * sizeof(float) * COEFFICIENT);
        pipe.InitBuffer(outQueue, BUFFER_NUM, processTileLength * sizeof(float));

        // Process in tiles
        uint32_t remaining = blockLength;
        uint32_t currentOffset = 0;

        while (remaining > 0) {
            uint32_t currentTileLength = (remaining > processTileLength) ? processTileLength : remaining;
            uint32_t complexTileLength = currentTileLength * COEFFICIENT;

            LocalTensor<float> xLocal = inQueue.AllocTensor<float>();
            DataCopy(xLocal, xGm[currentOffset * COEFFICIENT], complexTileLength);
            inQueue.EnQue(xLocal);

            LocalTensor<float> input = inQueue.DeQue<float>();
            LocalTensor<float> result = outQueue.AllocTensor<float>();

            ExtractRealPart(result, input, currentTileLength);

            outQueue.EnQue(result);
            inQueue.FreeTensor(input);

            LocalTensor<float> output = outQueue.DeQue<float>();
            DataCopy(yGm[currentOffset], output, currentTileLength);
            outQueue.FreeTensor(output);

            currentOffset += currentTileLength;
            remaining -= currentTileLength;
        }

    } else if (TILING_KEY_IS(FLOAT16_MODE)) {
        // float16 -> float16: identity
        GlobalTensor<half> xGm;
        GlobalTensor<half> yGm;
        xGm.SetGlobalBuffer((__gm__ half*)x + blockOffset);
        yGm.SetGlobalBuffer((__gm__ half*)y + blockOffset);

        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, blockLength * sizeof(half));

        LocalTensor<half> xLocal = ubBuf.Get<half>();
        DataCopy(xLocal, xGm, blockLength);
        DataCopy(yGm, xLocal, blockLength);
    } else if (TILING_KEY_IS(FLOAT_MODE)) {
        // float -> float: identity
        GlobalTensor<float> xGm;
        GlobalTensor<float> yGm;
        xGm.SetGlobalBuffer((__gm__ float*)x + blockOffset);
        yGm.SetGlobalBuffer((__gm__ float*)y + blockOffset);

        TPipe pipe;
        TBuf<TPosition::VECCALC> ubBuf;
        pipe.InitBuffer(ubBuf, blockLength * sizeof(float));

        LocalTensor<float> xLocal = ubBuf.Get<float>();
        DataCopy(xLocal, xGm, blockLength);
        DataCopy(yGm, xLocal, blockLength);
    }
}
