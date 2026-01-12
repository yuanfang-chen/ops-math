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
 * \file hypot_sca.h
 * \brief
 */
#ifndef HYPOT_SCA_H
#define HYPOT_SCA_H
#include "kernel_operator.h"
#include "my_kernel.h"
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
        this->mmOutputDims = mmOutputDims;
        this->nOutputDims = nOutputDims;
        this->totalSize = totalSize;
        this->beginIndex = 0;

        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            beginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            beginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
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
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(63) * 1024 / BufferNum_sca);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum_sca, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_sca, spaceSize + 32);
        } else {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(27) * 1024 / BufferNum_sca);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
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

        LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
        if constexpr (std::is_same<T, float>::value) {
            Compute_iter(outLocal, inputLocal, otherLocal, iterSize);
        } else {
            LocalTensor<float> inputLocal_fp32 = tmpBuf.AllocTensor<float>();
            LocalTensor<float> otherLocal_fp32 = inputLocal_fp32[iterSize];
            LocalTensor<float> outLocal_fp32 = inputLocal.template ReinterpretCast<float>();
            Cast(inputLocal_fp32, inputLocal, RoundMode::CAST_NONE, iterSize);
            Cast(otherLocal_fp32, otherLocal, RoundMode::CAST_NONE, iterSize);
            Compute_iter(outLocal_fp32, inputLocal_fp32, otherLocal_fp32, iterSize);
            tmpBuf.FreeTensor<float>(inputLocal_fp32);
            Cast(outLocal, outLocal_fp32, RoundMode::CAST_RINT, iterSize);
        }
        inputBuf.FreeTensor<T>(inputLocal);

        outBuf.EnQue<T>(outLocal);
        outLocal = outBuf.DeQue<T>();
        DataCopy(outGm[offset], outLocal, iterSize);
        outBuf.FreeTensor<T>(outLocal);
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
    TQue<QuePosition::VECIN, 1> inputBuf;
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
};
#endif // HYPOT_SCA_H