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
 * \file hypot.h
 * \brief
 */
#ifndef HYPOT_H_
#define HYPOT_H_
#include "kernel_operator.h"
#include "hypot_tiling_key.h"
#include "hypot_tiling_data.h"
#include "common.h"
using namespace AscendC;

constexpr uint32_t BufferNum_sca = 1;
template <typename T>
class KernelHypot_sca {
public:
    __aicore__ inline KernelHypot_sca() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;
        this->mmInputDims = mmInputDims;
        this->mmOtherDims = mmOtherDims;
        this->nOutputDims = nOutputDims;
        this->totalSize = totalSize;
        this->mmOutputDims = mmOutputDims;

        this->beginIndex = 0;

        GetTilingOffset(smallSize, incSize, formerNum, this->size, this->beginIndex);

        this->inputSize = 1;
        this->otherSize = 1;
        for (int i = 0; i < nOutputDims; i++) {
            this->inputSize *= mmInputDims[i];
            this->otherSize *= mmOtherDims[i];
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out, totalSize);
        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = CalcSpace<T>(size, 63, BufferNum_sca, this->n_elements_per_iter, this->smallLoopTimes);
            pipe->InitBuffer(inputBuf, BufferNum_sca, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_sca, spaceSize + 32);
        } else {
            uint32_t spaceSize = CalcSpace<T>(size, 27, BufferNum_sca, this->n_elements_per_iter, this->smallLoopTimes);
            pipe->InitBuffer(inputBuf, BufferNum_sca, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_sca, spaceSize + 32);
            pipe->InitBuffer(tmpBuf, BufferNum_sca, spaceSize * 4);
        }
    }
    __aicore__ inline int mapIndex(int outputIdx, uint32_t *inputShape, uint32_t *outputShape, const int nDims) {
        int inputIdx = 0;
        int stride = 1;
        int remainingIdx = outputIdx;
        for (int dim = nDims - 1; dim >= 0; --dim) {
            int coord = remainingIdx % outputShape[dim];
            remainingIdx = remainingIdx / outputShape[dim];
            if (inputShape[dim] != 1) {
                inputIdx += coord * stride;
                stride *= inputShape[dim];
            }
        }
        return inputIdx;
    }
    __aicore__ inline void CopyInBroadcastSca(const GlobalTensor<T> &srcGm, const LocalTensor<T> &inputLocal, uint32_t offset, uint32_t iterSize,
                                              uint32_t *inputShape, uint32_t *outputShape, const int nDims) {
        for (uint32_t i = 0; i < iterSize; i++) {
            int outputIdx = i + offset;
            int inputIdx = mapIndex(outputIdx, inputShape, outputShape, nDims);
            T val = srcGm.GetValue(inputIdx);
            inputLocal(i) = val;
        }
    }
    __aicore__ inline void Process_iter(uint32_t offset, uint32_t iterSize) {
        LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
        LocalTensor<T> otherLocal = inputLocal[iterSize];

        if (inputSize != totalSize) {
            CopyInBroadcastSca(inputGm, inputLocal, offset, iterSize, mmInputDims, mmOutputDims, nOutputDims);
        } else {
            DataCopy(inputLocal, inputGm[offset], iterSize);
        }
        if (otherSize != totalSize) {
            CopyInBroadcastSca(otherGm, otherLocal, offset, iterSize, mmOtherDims, mmOutputDims, nOutputDims);
        } else {
            DataCopy(otherLocal, otherGm[offset], iterSize);
        }

        inputBuf.EnQue<T>(inputLocal);
        inputLocal = inputBuf.DeQue<T>();

        LocalTensor<T> outLocal_sca = outBuf.AllocTensor<T>();
        ComputeWithCast(outLocal_sca, inputLocal, otherLocal, tmpBuf, iterSize);

        inputBuf.FreeTensor<T>(inputLocal);

        outBuf.EnQue<T>(outLocal_sca);
        outLocal_sca = outBuf.DeQue<T>();
        DataCopy(outGm[offset], outLocal_sca, iterSize);
        outBuf.FreeTensor<T>(outLocal_sca);
    }

    __aicore__ inline void Process() {
        uint32_t blockBeginIndex = 0;
        for (uint32_t i = 0; i < smallLoopTimes - 1; ++i) {
            Process_iter(blockBeginIndex + beginIndex, n_elements_per_iter);
            blockBeginIndex += n_elements_per_iter;
        }
        uint32_t iterSize = min(n_elements_per_iter, size - blockBeginIndex);
        Process_iter(blockBeginIndex + beginIndex, iterSize);
    }

private:
    TPipe *pipe;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> otherGm;
    GlobalTensor<T> outGm;

    uint32_t size;
    uint32_t smallLoopTimes;
    uint32_t n_elements_per_iter;

    uint32_t inputSize;
    uint32_t totalSize;
    uint32_t otherSize;

    uint32_t *mmInputDims;
    uint32_t *mmOtherDims;
    uint32_t *mmOutputDims;
    int nOutputDims;
    uint32_t beginIndex;
    uint32_t max_size_for_broadcast;

    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
};
constexpr uint32_t BufferNum_broadcast_3 = 1;
template <typename T>
class KernelHypot_broadcast_3 {
public:
    __aicore__ inline KernelHypot_broadcast_3() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;

        this->D = mmOutputDims[0];
        this->H = mmOutputDims[1];
        this->W = mmOutputDims[2];

        this->beginIndex = 0;
        GetTilingOffset(smallSize, incSize, formerNum, this->size, this->beginIndex);

        if (beginIndex + size > D) {
            this->size = D - beginIndex;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + beginIndex * H * W, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other + beginIndex * W, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out + beginIndex * H * W, totalSize);

        real_W = (W * sizeof(T) + 31) / 32 * 32 / sizeof(T);
        if constexpr (std::is_same<T, float>::value) {
            uint32_t max_x = 63 * 1024 / (real_W * sizeof(T)) / BufferNum_broadcast_3;
            n_lines_per_iter = (H > max_x) ? max_x : H;
            this->n_elements_per_iter = n_lines_per_iter * real_W;
            uint32_t spaceSize = n_elements_per_iter * sizeof(T);
            this->bigLoopTimes = size;
            this->smallLoopTimes = (H + n_lines_per_iter - 1) / n_lines_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum_broadcast_3, spaceSize);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_3, spaceSize);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_3, spaceSize + 32);
        } else {
            uint32_t max_x = 27 * 1024 / (real_W * sizeof(T)) / BufferNum_broadcast_3;
            n_lines_per_iter = (H > max_x) ? max_x : H;
            this->n_elements_per_iter = n_lines_per_iter * real_W;
            uint32_t spaceSize = n_elements_per_iter * sizeof(T);
            this->bigLoopTimes = size;
            this->smallLoopTimes = (H + n_lines_per_iter - 1) / n_lines_per_iter;

            pipe->InitBuffer(inputBuf, BufferNum_broadcast_3, spaceSize + 256);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_3, spaceSize + 256);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_3, spaceSize + 256);
            pipe->InitBuffer(tmpBuf, BufferNum_broadcast_3, spaceSize * 4 + 256);
        }
    }
    __aicore__ inline void Process_iter(uint32_t otherLocal_offset) {
        DataCopyExtParams copyParams{(uint16_t)1, (uint32_t)(W * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

        LocalTensor<T> otherLocal = otherBuf.AllocTensor<T>();
        DataCopyPad(otherLocal, otherGm[otherLocal_offset], copyParams, padParams);
        otherBuf.EnQue<T>(otherLocal);
        otherLocal = otherBuf.DeQue<T>();

        if constexpr (std::is_same<T, bfloat16_t>::value) {
            BinaryBroadcastFirstAxis(otherLocal.template ReinterpretCast<half>(), otherLocal.template ReinterpretCast<half>(), n_lines_per_iter, real_W);
        } else {
            BinaryBroadcastFirstAxis(otherLocal, otherLocal, n_lines_per_iter, real_W);
        }
        uint32_t currLine = 0;

        for (int32_t i = 0; i < smallLoopTimes; i++) {
            uint32_t iterSize = min((uint32_t)n_lines_per_iter, (uint32_t)(H - currLine)) * real_W;
            uint32_t half_iterSize = iterSize / 2 / 16 * 16;

            LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
            uint32_t outputIdx = currLine * W + otherLocal_offset * H;
            uint16_t blockCount = iterSize / real_W;
            uint32_t blockLen = W * sizeof(T);
            DataCopyExtParams copyParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(inputLocal, inputGm[outputIdx], copyParams, padParams);

            inputBuf.EnQue<T>(inputLocal);
            inputLocal = inputBuf.DeQue<T>();
            LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
            ComputeWithCastSplit(outLocal, inputLocal, otherLocal, tmpBuf, iterSize);

            inputBuf.FreeTensor<T>(inputLocal);
            outBuf.EnQue<T>(outLocal);
            outLocal = outBuf.DeQue<T>();
            DataCopyExtParams storeParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPad(outGm[outputIdx], outLocal, storeParams);
            outBuf.FreeTensor<T>(outLocal);
            currLine += n_lines_per_iter;
        }
        otherBuf.FreeTensor<T>(otherLocal);
    }
    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < bigLoopTimes; ++i) {
            Process_iter(i * W);
        }
    }

private:
    TPipe *pipe;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> otherGm;
    GlobalTensor<T> outGm;
    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECIN, 1> otherBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    uint32_t bigLoopTimes;
    uint32_t size;
    uint32_t n_elements_per_iter;
    uint32_t smallLoopTimes;

    uint32_t beginIndex;
    uint32_t max_size_for_broadcast;
    int D;
    int H;
    int W;
    int real_W;
    int n_lines_per_iter;
};
constexpr uint32_t BufferNum_broadcast_cols = 1;
template <typename T>
class KernelHypot_broadcast_cols {
public:
    __aicore__ inline KernelHypot_broadcast_cols() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;
        this->totalSize = totalSize;

        Parse3Dims(nOutputDims, mmOutputDims, this->D, this->H, this->W);

        this->beginIndex = 0;
        GetTilingOffset(smallSize, incSize, formerNum, this->size, this->beginIndex);

        if (beginIndex + size > H) {
            this->size = H - beginIndex;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + beginIndex * W, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other + beginIndex, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out + beginIndex * W, totalSize);

        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = CalcSpace<T>(W, 63, BufferNum_broadcast_cols, this->n_elements_per_iter, this->smallLoopTimes);
            pipe->InitBuffer(inputBuf, BufferNum_broadcast_cols, spaceSize);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_cols, spaceSize);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_cols, spaceSize + 32);
        } else {
            uint32_t spaceSize = CalcSpace<T>(W, 27, BufferNum_broadcast_cols, this->n_elements_per_iter, this->smallLoopTimes);
            pipe->InitBuffer(inputBuf, BufferNum_broadcast_cols, spaceSize + 256);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_cols, spaceSize + 256);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_cols, spaceSize + 256);
            pipe->InitBuffer(tmpBuf, BufferNum_broadcast_cols, spaceSize * 4 + 256);
        }
    }
    __aicore__ inline void Process_iter(uint32_t offset, uint32_t outputIdxOffset) {
        uint32_t iterSize = n_elements_per_iter;
        LocalTensor<T> otherLocal = otherBuf.AllocTensor<T>();
        Duplicate(otherLocal, otherGm.GetValue(offset), iterSize);

        uint32_t outputIdx = 0;
        for (uint32_t i = 0; i < smallLoopTimes; ++i) {
            iterSize = min(n_elements_per_iter, W - outputIdx);
            uint32_t half_iterSize = iterSize / 2 / 16 * 16;

            uint16_t blockCount = 1;
            uint32_t blockLen = iterSize * sizeof(T);
            DataCopyExtParams copyParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

            LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
            DataCopyPad(inputLocal, inputGm[outputIdx + outputIdxOffset], copyParams, padParams);
            inputBuf.EnQue<T>(inputLocal);
            inputLocal = inputBuf.DeQue<T>();
            LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
            ComputeWithCastSplit(outLocal, inputLocal, otherLocal, tmpBuf, iterSize);

            inputBuf.FreeTensor<T>(inputLocal);
            outBuf.EnQue<T>(outLocal);
            outLocal = outBuf.DeQue<T>();
            DataCopyExtParams storeParams{blockCount, blockLen, 0, 0, 0};
            DataCopyPad(outGm[outputIdx + outputIdxOffset], outLocal, storeParams);
            outBuf.FreeTensor<T>(outLocal);

            outputIdx += n_elements_per_iter;
        }
        otherBuf.FreeTensor<T>(otherLocal);
    }
    __aicore__ inline void Process() {
        for (uint32_t i = 0; i < size; ++i) {
            Process_iter(i, i * W);
        }
    }

private:
    TPipe *pipe;
    GlobalTensor<T> inputGm;
    GlobalTensor<T> otherGm;
    GlobalTensor<T> outGm;
    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECIN, 1> otherBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    uint32_t smallLoopTimes;
    uint32_t n_elements_per_iter;
    uint32_t size;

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
constexpr uint32_t BufferNum_broadcast = 1;
template <typename T>
class KernelHypot_broadcast {
public:
    __aicore__ inline KernelHypot_broadcast() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;

        Parse3Dims(nOutputDims, mmOutputDims, this->D, this->H, this->W);
        this->beginIndex = 0;
        GetTilingOffset(smallSize, incSize, formerNum, this->size, this->beginIndex);
        if (beginIndex + size > W) {
            this->size = W - beginIndex;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + beginIndex, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other + beginIndex, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out + beginIndex, totalSize);

        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = CalcSpace<T>(size, 63, BufferNum_broadcast, this->n_elements_per_iter, this->smallLoopTimes);
            pipe->InitBuffer(inputBuf, BufferNum_broadcast, spaceSize);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast, spaceSize);
            pipe->InitBuffer(outBuf, BufferNum_broadcast, spaceSize + 32);
        } else {
            uint32_t spaceSize = CalcSpace<T>(size, 27, BufferNum_broadcast, this->n_elements_per_iter, this->smallLoopTimes);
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
            ComputeWithCastSplit(outLocal, inputLocal, otherLocal, tmpBuf, iterSize);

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

    uint32_t smallLoopTimes;
    uint32_t n_elements_per_iter;

    uint32_t beginIndex;
    uint32_t max_size_for_broadcast;
    int D;
    int H;
    int W;
    uint32_t size;

    TQue<QuePosition::VECIN, 1> inputBuf;
    TQue<QuePosition::VECIN, 1> otherBuf;
    TQue<QuePosition::VECOUT, 1> outBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
};
#endif  // HYPOT_H_