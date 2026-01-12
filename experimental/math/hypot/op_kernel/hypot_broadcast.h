/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hypot_broadcast.h
 * \brief
 */
#ifndef HYPOT_BROADCAST_H
#define HYPOT_BROADCAST_H
#include "kernel_operator.h"
using namespace AscendC;
constexpr uint32_t BufferNum_broadcast = 1;
template <typename T>
class KernelHypot_broadcast {
public:
    __aicore__ inline KernelHypot_broadcast() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;
        this->mmInputDims = mmInputDims;
        this->mmOtherDims = mmOtherDims;
        this->mmOutputDims = mmOutputDims;
        this->nOutputDims = nOutputDims;
        this->totalSize = totalSize;

        if (nOutputDims == 2) {
            this->D = 1;
            this->H = mmOutputDims[0];
            this->W = mmOutputDims[1];
        } else if (nOutputDims == 3) {
            this->D = mmOutputDims[0];
            this->H = mmOutputDims[1];
            this->W = mmOutputDims[2];
        }

        this->beginIndex = 0;
        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            beginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            beginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
        if (beginIndex + size > W) {
            this->size = W - beginIndex;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + beginIndex, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other + beginIndex, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out + beginIndex, totalSize);

        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(63) * 1024 / BufferNum_broadcast);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum_broadcast, spaceSize);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast, spaceSize);
            pipe->InitBuffer(outBuf, BufferNum_broadcast, spaceSize + 32);
        } else {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(27) * 1024 / BufferNum_broadcast);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum_broadcast, spaceSize + 256);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast, spaceSize + 256);
            pipe->InitBuffer(outBuf, BufferNum_broadcast, spaceSize + 256);
            pipe->InitBuffer(tmpBuf, BufferNum_broadcast, spaceSize * 4 + 256);
        }
    }
    __aicore__ inline void Process_iter(uint32_t offset, uint32_t iterSize) {
        uint16_t blockCount = 1;
        uint32_t blockLen = iterSize * sizeof(T);
        DataCopyExtParams copyParams{blockCount, blockLen, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        LocalTensor<T> otherLocal = otherBuf.AllocTensor<T>();
        DataCopyPad(otherLocal, otherGm[offset], copyParams, padParams);
        otherBuf.EnQue<T>(otherLocal);
        otherLocal = otherBuf.DeQue<T>();
        uint32_t half_iterSize = iterSize / 2 / 16 * 16;
        for (int32_t i = 0; i < H; i++) {
            LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
            uint32_t outputIdx = i * W + offset;
            DataCopyPad(inputLocal, inputGm[outputIdx], copyParams, padParams);

            inputBuf.EnQue<T>(inputLocal);
            inputLocal = inputBuf.DeQue<T>();
            LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
            if constexpr (std::is_same<T, float>::value) {
                Compute_iter(outLocal, inputLocal, otherLocal, iterSize);
            } else {
                LocalTensor<float> inputLocal_fp32 = tmpBuf.AllocTensor<float>();
                LocalTensor<float> otherLocal_fp32 = inputLocal_fp32[(iterSize + 7) / 8 * 8];
                LocalTensor<float> outLocal_fp32 = inputLocal.template ReinterpretCast<float>();
                Cast(inputLocal_fp32, inputLocal, RoundMode::CAST_NONE, iterSize);
                Cast(otherLocal_fp32, otherLocal, RoundMode::CAST_NONE, iterSize);
                Compute_iter(outLocal_fp32, inputLocal_fp32, otherLocal_fp32, half_iterSize);
                Cast(outLocal, outLocal_fp32, RoundMode::CAST_RINT, half_iterSize);
                Compute_iter(outLocal_fp32, inputLocal_fp32[half_iterSize], otherLocal_fp32[half_iterSize], iterSize - half_iterSize);
                Cast(outLocal[half_iterSize], outLocal_fp32, RoundMode::CAST_RINT, iterSize - half_iterSize);
                tmpBuf.FreeTensor<float>(inputLocal_fp32);
            }

            inputBuf.FreeTensor<T>(inputLocal);
            outBuf.EnQue<T>(outLocal);
            outLocal = outBuf.DeQue<T>();
            DataCopyExtParams storeParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPad(outGm[outputIdx], outLocal, storeParams);
            outBuf.FreeTensor<T>(outLocal);
        }
        otherBuf.FreeTensor<T>(otherLocal);
    }
    __aicore__ inline void Process() {
        uint32_t blockBeginIndex = 0;
        for (uint32_t i = 0; i < smallLoopTimes - 1; ++i) {
            Process_iter(blockBeginIndex, n_elements_per_iter);
            blockBeginIndex += n_elements_per_iter;
        }
        uint32_t iterSize = min(n_elements_per_iter, size - blockBeginIndex);
        Process_iter(blockBeginIndex, iterSize);
    }

private:
    TPipe *pipe;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> otherGm;
    GlobalTensor<T> outGm;
    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECIN, 1> otherBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
    uint32_t size;
    uint32_t smallLoopTimes;
    uint32_t n_elements_per_iter;

    uint32_t totalSize;
    uint32_t inputSize;
    uint32_t otherSize;

    uint32_t *mmInputDims;
    uint32_t *mmOtherDims;
    uint32_t *mmOutputDims;
    int nOutputDims;
    uint32_t beginIndex;
    uint32_t max_size_for_broadcast;
    int D;
    int H;
    int W;
};
#endif // HYPOT_BROADCAST_H