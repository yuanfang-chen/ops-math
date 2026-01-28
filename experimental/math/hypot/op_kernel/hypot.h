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
using namespace AscendC;
__aicore__ inline uint32_t FindClosestPowerOfTwo(uint32_t n) {
    constexpr uint32_t totalShiftBits = 63;
    return totalShiftBits - ScalarCountLeadingZero(n);
}
template <typename T>
__aicore__ inline void BinaryBroadcastFirstAxis(const LocalTensor<T> &dstTensor, const LocalTensor<T> &srcTensor, uint32_t firstAxis, uint32_t lastAxis) {
    uint32_t k = FindClosestPowerOfTwo(firstAxis);
    uint32_t splitK = 1 << k;
    uint32_t remain = firstAxis - splitK;

    LocalTensor<T> currBuff = dstTensor;
    if (splitK >= 1) {
        Adds(currBuff, srcTensor, static_cast<T>(0.0), lastAxis);
    }
    uint32_t stride = 1;
    while (stride < splitK) {
        uint32_t copyRows = stride;
        uint32_t totalRows = stride * 2;
        Adds<T>(currBuff[stride * lastAxis], currBuff, static_cast<T>(0.0), lastAxis * copyRows);
        stride <<= 1;
    }

    if (remain > 0) {
        Adds(currBuff[splitK * lastAxis], currBuff, static_cast<T>(0.0), lastAxis * remain);
    }
}
__aicore__ inline void Compute_iter(const LocalTensor<float> &outLocal, const LocalTensor<float> &inputLocal, const LocalTensor<float> &otherLocal,
                                    uint32_t iterSize) {
    LocalTensor<float> maxLocal = outLocal;
    LocalTensor<float> minLocal = inputLocal;
    Abs(inputLocal, inputLocal, iterSize);
    Abs(otherLocal, otherLocal, iterSize);
    Max(maxLocal, inputLocal, otherLocal, iterSize);
    Min(minLocal, inputLocal, otherLocal, iterSize);
    Div(minLocal, minLocal, maxLocal, iterSize);
    Mul(minLocal, minLocal, minLocal, iterSize);
    Adds(minLocal, minLocal, static_cast<float>(1.0), iterSize);
    Sqrt(minLocal, minLocal, iterSize);
    Mul(outLocal, maxLocal, minLocal, iterSize);
}
constexpr uint32_t BufferNum = 1;
constexpr uint32_t BufferNum_spec = 1;
template <typename T, bool isBroadcast = false>
class KernelHypot {
public:
    __aicore__ inline KernelHypot() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, TPipe *pipeIn) {
        this->pipe = pipeIn;

        uint32_t srcBeginIndex = 0;
        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            srcBeginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            srcBeginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + srcBeginIndex, size);
        otherGm.SetGlobalBuffer((__gm__ T *)other + srcBeginIndex, size);
        outGm.SetGlobalBuffer((__gm__ T *)out + srcBeginIndex, size);
        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(63) * 1024 / BufferNum);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum, spaceSize + 32);
        } else {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(27) * 1024 / BufferNum);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum, spaceSize + 32);
            pipe->InitBuffer(tmpBuf, BufferNum, spaceSize * 4);
        }
    }
    __aicore__ inline void Init_Broadcast(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum,
                                          uint32_t totalSize, uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims,
                                          TPipe *pipeIn) {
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
        max_size_for_broadcast = 1;
        if (this->inputSize != this->totalSize) {
            max_size_for_broadcast = max(this->inputSize, max_size_for_broadcast);
        }
        if (this->otherSize != this->totalSize) {
            max_size_for_broadcast = max(this->otherSize, max_size_for_broadcast);
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out, totalSize);
        if constexpr (std::is_same<DTYPE_INPUT, float>::value) {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(192 / 8) * 1024 / BufferNum_spec);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            // 广播张量最大个数：24K。
            //  tmpBuf最小 spaceSize*4
            pipe->InitBuffer(tmpBuf, BufferNum_spec, max((uint32_t)(spaceSize * 5), (uint32_t)(max_size_for_broadcast * sizeof(T) + spaceSize)));
            pipe->InitBuffer(inputBuf, BufferNum_spec, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_spec, spaceSize);
        } else {
            uint32_t spaceSize = min((uint32_t)(size * sizeof(T)), (uint32_t)(192 / 12) * 1024 / BufferNum_spec);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (size + n_elements_per_iter - 1) / n_elements_per_iter;
            // 广播张量最大个数：24K。
            //  tmpBuf最小 spaceSize*8
            pipe->InitBuffer(tmpBuf, BufferNum_spec, max((uint32_t)(spaceSize * 9), (uint32_t)(max_size_for_broadcast * sizeof(T) + spaceSize * 2)));
            pipe->InitBuffer(inputBuf, BufferNum_spec, spaceSize * 2);
            pipe->InitBuffer(outBuf, BufferNum_spec, spaceSize);
        }
    }
    // 会修改outputIdx的值
    __aicore__ inline void mapIndex(const LocalTensor<int> &inputIdx, const LocalTensor<int> &outputIdx, const LocalTensor<float> &tmpLocal, const int calCount,
                                    uint32_t *inputShape, uint32_t *outputShape, const int nDims) {
        LocalTensor<float> temp_float = tmpLocal;
        LocalTensor<float> tmpRemainingIdx_float = tmpLocal[calCount];

        LocalTensor<float> remainingIdx_float = outputIdx.template ReinterpretCast<float>();
        LocalTensor<float> inputIdx_float = inputIdx.template ReinterpretCast<float>();
        Cast(remainingIdx_float, outputIdx, RoundMode::CAST_NONE, calCount);

        Duplicate(inputIdx_float, (float)0.0, calCount);

        int stride = 1;// 输入张量的步长累积

        for (int dim = nDims - 1; dim >= 0; --dim) {// 从尾向头处理
            int intermediate = outputShape[dim]; // 将 uint32_t 转换为 int32_t
            float result = intermediate;   // 再将 int32_t 转换为 float
            Duplicate(temp_float, result, calCount);
            // 暂存一下remainingIdx_float
            Adds(tmpRemainingIdx_float, remainingIdx_float, (float)0.0, calCount);

            Div(remainingIdx_float, remainingIdx_float, temp_float, calCount);
            // 截断remainingIdx_float
            Cast(outputIdx, remainingIdx_float, RoundMode::CAST_FLOOR, calCount);
            Cast(remainingIdx_float, outputIdx, RoundMode::CAST_NONE, calCount);

            Mul(temp_float, remainingIdx_float, temp_float, calCount);

            Sub(temp_float, tmpRemainingIdx_float, temp_float, calCount);
            if (inputShape[dim] != 1) {
                Muls(temp_float, temp_float, (float)stride, calCount);
                Add(inputIdx_float, inputIdx_float, temp_float, calCount);
                stride *= inputShape[dim];
            }
        }
        Cast(inputIdx, inputIdx_float, RoundMode::CAST_RINT, calCount);
    }
    // tmpLocal大小至少为 iterSize *16 B
    // srcSize就必须小于等于 iterSize *12 B
    __aicore__ inline void CopyInBroadcast(const GlobalTensor<T> &srcGm, const LocalTensor<T> &inputLocal, const LocalTensor<uint8_t> &tmpLocal,
                                           uint32_t offset, uint32_t iterSize, uint32_t *inputShape, uint32_t *outputShape, const int nDims,
                                           const uint32_t srcSize) {
        LocalTensor<int> outputIdxTensor = (tmpLocal[iterSize * 8]).template ReinterpretCast<int>();
        // 不能被修改
        LocalTensor<int> inputIdxTensor =
            (tmpLocal[max(((uint32_t)(max_size_for_broadcast * sizeof(T) + 31u) / 32u * 32u), (uint32_t)(iterSize * 12u))]).template ReinterpretCast<int>();

        CreateVecIndex(outputIdxTensor, (int)offset, iterSize);
        mapIndex(inputIdxTensor, outputIdxTensor, tmpLocal.template ReinterpretCast<float>(), iterSize, inputShape, outputShape, nDims);
        // srcLocal最多分配 iterSize *12 B
        LocalTensor<T> srcLocal = tmpLocal.template ReinterpretCast<T>();

        uint16_t blockCount = 1;
        uint32_t blockLen = srcSize * sizeof(T);
        DataCopyExtParams copyParams{blockCount, blockLen, 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        int32_t eventIDS_V_MTE2_0 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
        SetFlag<AscendC::HardEvent::V_MTE2>(eventIDS_V_MTE2_0);
        WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDS_V_MTE2_0);

        DataCopyPad(srcLocal, srcGm, copyParams, padParams);

        int32_t eventIDS_MTE2_V_0 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        SetFlag<AscendC::HardEvent::MTE2_V>(eventIDS_MTE2_V_0);
        WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDS_MTE2_V_0);

        if constexpr (std::is_same<DTYPE_INPUT, float>::value) {
            ShiftLeft(inputIdxTensor, inputIdxTensor, 2, iterSize);
        } else {
            ShiftLeft(inputIdxTensor, inputIdxTensor, 1, iterSize);
        }
        Gather(inputLocal, srcLocal, inputIdxTensor.template ReinterpretCast<uint32_t>(), 0, iterSize);
    }
    __aicore__ inline void Process_iter(uint32_t offset, uint32_t iterSize) {
        LocalTensor<T> inputLocal = inputBuf.AllocTensor<T>();
        LocalTensor<T> otherLocal = inputLocal[iterSize];

        // 从全局内存读取数据到本地内存
        if constexpr (isBroadcast) {
            LocalTensor<uint8_t> tmpLocal = tmpBuf.AllocTensor<uint8_t>();
            if (inputSize != totalSize) {
                CopyInBroadcast(inputGm, inputLocal, tmpLocal, offset, iterSize, mmInputDims, mmOutputDims, nOutputDims, inputSize);
            } else {
                DataCopy(inputLocal, inputGm[offset], iterSize);
            }
            if (otherSize != totalSize) {
                CopyInBroadcast(otherGm, otherLocal, tmpLocal, offset, iterSize, mmOtherDims, mmOutputDims, nOutputDims, otherSize);
            } else {
                DataCopy(otherLocal, otherGm[offset], iterSize);
            }
            tmpBuf.FreeTensor<uint8_t>(tmpLocal);
        } else {
            DataCopy(inputLocal, inputGm[offset], iterSize);
            DataCopy(otherLocal, otherGm[offset], iterSize);
        }
        inputBuf.EnQue<T>(inputLocal);
        inputLocal = inputBuf.DeQue<T>();

        LocalTensor<T> outLocal = outBuf.AllocTensor<T>();
        if constexpr (isBroadcast) {
            PipeBarrier<PIPE_ALL>();
        }
        // 计算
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
        // 将结果写回全局内存
        DataCopy(outGm[offset], outLocal, iterSize);
        outBuf.FreeTensor<T>(outLocal);
    }
    __aicore__ inline void Process() {
        uint32_t blockBeginIndex = 0;
        for (uint32_t i = 0; i < smallLoopTimes - 1; ++i) {
            if constexpr (isBroadcast) {
                Process_iter(blockBeginIndex + beginIndex, n_elements_per_iter);
            } else {
                Process_iter(blockBeginIndex, n_elements_per_iter);
            }
            blockBeginIndex += n_elements_per_iter;
        }
        uint32_t iterSize = min(n_elements_per_iter, size - blockBeginIndex);
        if constexpr (isBroadcast) {
            Process_iter(blockBeginIndex + beginIndex, iterSize);
        } else {
            Process_iter(blockBeginIndex, iterSize);
        }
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
constexpr uint32_t BufferNum_broadcast_3 = 1;
template <typename T>
class KernelHypot_broadcast_3 {
public:
    __aicore__ inline KernelHypot_broadcast_3() {}
    __aicore__ inline void Init(GM_ADDR input, GM_ADDR other, GM_ADDR out, uint32_t smallSize, uint32_t incSize, uint32_t formerNum, uint32_t totalSize,
                                uint32_t *mmInputDims, uint32_t *mmOtherDims, uint32_t *mmOutputDims, uint8_t nOutputDims, TPipe *pipeIn) {
        this->pipe = pipeIn;
        this->mmInputDims = mmInputDims;
        this->mmOtherDims = mmOtherDims;
        this->mmOutputDims = mmOutputDims;
        this->nOutputDims = nOutputDims;
        this->totalSize = totalSize;

        this->D = mmOutputDims[0];
        this->H = mmOutputDims[1];
        this->W = mmOutputDims[2];

        this->beginIndex = 0;
        if (GetBlockIdx() < formerNum) {
            this->size = smallSize + incSize;
            beginIndex = this->size * GetBlockIdx();
        } else {
            this->size = smallSize;
            beginIndex = this->size * GetBlockIdx() + formerNum * incSize;
        }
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
    TQue<QuePosition::VECOUT, 1> outBuf;
    TQue<QuePosition::VECCALC, 1> tmpBuf;
    uint32_t size;
    uint32_t bigLoopTimes;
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
        if (beginIndex + size > H) {
            this->size = H - beginIndex;
        }
        inputGm.SetGlobalBuffer((__gm__ T *)input + beginIndex * W, totalSize);
        otherGm.SetGlobalBuffer((__gm__ T *)other + beginIndex, totalSize);
        outGm.SetGlobalBuffer((__gm__ T *)out + beginIndex * W, totalSize);

        if constexpr (std::is_same<T, float>::value) {
            uint32_t spaceSize = min((uint32_t)(W * sizeof(T)), (uint32_t)(63) * 1024 / BufferNum_broadcast_cols);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (W + n_elements_per_iter - 1) / n_elements_per_iter;
            pipe->InitBuffer(inputBuf, BufferNum_broadcast_cols, spaceSize);
            pipe->InitBuffer(otherBuf, BufferNum_broadcast_cols, spaceSize);
            pipe->InitBuffer(outBuf, BufferNum_broadcast_cols, spaceSize + 32);
        } else {
            uint32_t spaceSize = min((uint32_t)(W * sizeof(T)), (uint32_t)(27) * 1024 / BufferNum_broadcast_cols);
            this->n_elements_per_iter = spaceSize / sizeof(T);
            this->smallLoopTimes = (W + n_elements_per_iter - 1) / n_elements_per_iter;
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
#endif  // HYPOT_H_