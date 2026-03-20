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
 * \file pad_v3_grad_edge_simt.h
 * \brief pad_v3_grad_edge_simt
 */
#ifndef PAD_V3_GRAD_EDGE_SIMT_H
#define PAD_V3_GRAD_EDGE_SIMT_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "pad_v3_grad_struct.h"

constexpr int32_t EDGE_THREAD_DIM = 2048;
constexpr int32_t EDGE_HALF_THREAD_DIM = 1024;
constexpr int32_t EDGE_QUATER_THREAD_DIM = 512;
constexpr int32_t EDGE_EIGHTH_THREAD_DIM = 256;
constexpr int32_t EDGE_SIXTEENTH_THREAD_DIM = 128;
namespace PadV3Grad {
using namespace AscendC;

template <typename T>
class PadV3GradEdgeSimt {
public:
    __aicore__ inline PadV3GradEdgeSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    __aicore__ inline void Process();

private:
    GlobalTensor<T> mInputGM_;         // GM x
    GlobalTensor<T> mOutputGM_;        // GM y
    uint32_t mBlockIdx_;               // 核号
    const PadV3GradACTilingData* mTD_; // tilingData
};

template <typename T>
__aicore__ inline void PadV3GradEdgeSimt<T>::Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;
    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <uint8_t DIM>
__simt_callee__ __aicore__ void CalScope(
    uint64_t (*scopeIndex)[2], int64_t* inIndex, int64_t* outIndex, __ubuf__ int64_t* rightPads,
    __ubuf__ int64_t* outShapes)
{
    for (uint8_t i = 0; i < DIM; i++) {
        // 判断起始范围
        if (outIndex[i] == 0) {
            scopeIndex[i][0] = 0;
        } else {
            scopeIndex[i][0] = inIndex[i];
        }
        // 判断结束范围
        if (outIndex[i] == outShapes[i] - 1) {
            scopeIndex[i][1] = inIndex[i] + rightPads[i];
        } else {
            scopeIndex[i][1] = inIndex[i];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ bias = 0; // 误差累计项
            CastType_ total2 = 0;
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                uint64_t inputOffset = a0;
                CastType_ tmpVal;
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    tmpVal = __bfloat162float(inputGM[inputOffset]);
                } else if constexpr (std::is_same_v<T, float16_t>) {
                    tmpVal = __half2float(inputGM[inputOffset]);
                } else {
                    tmpVal = inputGM[inputOffset];
                }
                if (a0 < scopeIndex[0][1] / 2) {
                    CastType_ tmpValFix = tmpVal - bias;
                    CastType_ tmpTotal = total + tmpValFix;
                    bias = (tmpTotal - total) - tmpValFix;
                    total = tmpTotal;
                } else {
                    CastType_ tmpValFix = tmpVal - bias2;
                    CastType_ tmpTotal = total2 + tmpValFix;
                    bias2 = (tmpTotal - total2) - tmpValFix;
                    total2 = tmpTotal;
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HALF_THREAD_DIM) __aicore__ void SimtComputeEdgeDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ bias = 0; // 误差累计项
            CastType_ total2 = 0;
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    uint64_t inputOffset = a0 * inStrides[0] + a1;
                    CastType_ tmpVal;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        tmpVal = __bfloat162float(inputGM[inputOffset]);
                    } else if constexpr (std::is_same_v<T, float16_t>) {
                        tmpVal = __half2float(inputGM[inputOffset]);
                    } else {
                        tmpVal = inputGM[inputOffset];
                    }
                    if (a1 < scopeIndex[1][1] / 2) {
                        CastType_ tmpValFix = tmpVal - bias;
                        CastType_ tmpTotal = total + tmpValFix;
                        bias = (tmpTotal - total) - tmpValFix;
                        total = tmpTotal;
                    } else {
                        CastType_ tmpValFix = tmpVal - bias2;
                        CastType_ tmpTotal = total2 + tmpValFix;
                        bias2 = (tmpTotal - total2) - tmpValFix;
                        total2 = tmpTotal;
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_QUATER_THREAD_DIM) __aicore__ void SimtComputeEdgeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    for (uint64_t a2 = scopeIndex[2][0]; a2 <= scopeIndex[2][1]; ++a2) {
                        uint64_t inputOffset = a0 * inStrides[0] + a1 * inStrides[1] + a2;
                        CastType_ tmpVal;
                        if constexpr (std::is_same_v<T, bfloat16_t>) {
                            tmpVal = __bfloat162float(inputGM[inputOffset]);
                        } else if constexpr (std::is_same_v<T, float16_t>) {
                            tmpVal = __half2float(inputGM[inputOffset]);
                        } else {
                            tmpVal = inputGM[inputOffset];
                        }
                        if (a2 < scopeIndex[2][1] / 2) {
                            CastType_ tmpValFix = tmpVal - bias;
                            CastType_ tmpTotal = total + tmpValFix;
                            bias = (tmpTotal - total) - tmpValFix;
                            total = tmpTotal;
                        } else {
                            CastType_ tmpValFix = tmpVal - bias2;
                            CastType_ tmpTotal = total2 + tmpValFix;
                            bias2 = (tmpTotal - total2) - tmpValFix;
                            total2 = tmpTotal;
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    for (uint64_t a2 = scopeIndex[2][0]; a2 <= scopeIndex[2][1]; ++a2) {
                        for (uint64_t a3 = scopeIndex[3][0]; a3 <= scopeIndex[3][1]; ++a3) {
                            uint64_t inputOffset = a0 * inStrides[0] + a1 * inStrides[1] + a2 * inStrides[2] + a3;
                            CastType_ tmpVal;
                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                tmpVal = __bfloat162float(inputGM[inputOffset]);
                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                tmpVal = __half2float(inputGM[inputOffset]);
                            } else {
                                tmpVal = inputGM[inputOffset];
                            }
                            if (a3 < scopeIndex[3][1] / 2) {
                                CastType_ tmpValFix = tmpVal - bias;
                                CastType_ tmpTotal = total + tmpValFix;
                                bias = (tmpTotal - total) - tmpValFix;
                                total = tmpTotal;
                            } else {
                                CastType_ tmpValFix = tmpVal - bias2;
                                CastType_ tmpTotal = total2 + tmpValFix;
                                bias2 = (tmpTotal - total2) - tmpValFix;
                                total2 = tmpTotal;
                            }
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    for (uint64_t a2 = scopeIndex[2][0]; a2 <= scopeIndex[2][1]; ++a2) {
                        for (uint64_t a3 = scopeIndex[3][0]; a3 <= scopeIndex[3][1]; ++a3) {
                            for (uint64_t a4 = scopeIndex[4][0]; a4 <= scopeIndex[4][1]; ++a4) {
                                uint64_t inputOffset =
                                    a0 * inStrides[0] + a1 * inStrides[1] + a2 * inStrides[2] + a3 * inStrides[3] + a4;
                                CastType_ tmpVal;
                                if constexpr (std::is_same_v<T, bfloat16_t>) {
                                    tmpVal = __bfloat162float(inputGM[inputOffset]);
                                } else if constexpr (std::is_same_v<T, float16_t>) {
                                    tmpVal = __half2float(inputGM[inputOffset]);
                                } else {
                                    tmpVal = inputGM[inputOffset];
                                }
                                if (a4 < scopeIndex[4][1] / 2) {
                                    CastType_ tmpValFix = tmpVal - bias;
                                    CastType_ tmpTotal = total + tmpValFix;
                                    bias = (tmpTotal - total) - tmpValFix;
                                    total = tmpTotal;
                                } else {
                                    CastType_ tmpValFix = tmpVal - bias2;
                                    CastType_ tmpTotal = total2 + tmpValFix;
                                    bias2 = (tmpTotal - total2) - tmpValFix;
                                    total2 = tmpTotal;
                                }
                            }
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimSix(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    for (uint64_t a2 = scopeIndex[2][0]; a2 <= scopeIndex[2][1]; ++a2) {
                        for (uint64_t a3 = scopeIndex[3][0]; a3 <= scopeIndex[3][1]; ++a3) {
                            for (uint64_t a4 = scopeIndex[4][0]; a4 <= scopeIndex[4][1]; ++a4) {
                                for (uint64_t a5 = scopeIndex[5][0]; a5 <= scopeIndex[5][1]; ++a5) {
                                    uint64_t inputOffset = a0 * inStrides[0] + a1 * inStrides[1] + a2 * inStrides[2] +
                                                           a3 * inStrides[3] + a4 * inStrides[4] + a5;
                                    CastType_ tmpVal;
                                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                                        tmpVal = __bfloat162float(inputGM[inputOffset]);
                                    } else if constexpr (std::is_same_v<T, float16_t>) {
                                        tmpVal = __half2float(inputGM[inputOffset]);
                                    } else {
                                        tmpVal = inputGM[inputOffset];
                                    }
                                    if (a5 < scopeIndex[5][1] / 2) {
                                        CastType_ tmpValFix = tmpVal - bias;
                                        CastType_ tmpTotal = total + tmpValFix;
                                        bias = (tmpTotal - total) - tmpValFix;
                                        total = tmpTotal;
                                    } else {
                                        CastType_ tmpValFix = tmpVal - bias2;
                                        CastType_ tmpTotal = total2 + tmpValFix;
                                        bias2 = (tmpTotal - total2) - tmpValFix;
                                        total2 = tmpTotal;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_SIXTEENTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimSeven(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    for (uint64_t a2 = scopeIndex[2][0]; a2 <= scopeIndex[2][1]; ++a2) {
                        for (uint64_t a3 = scopeIndex[3][0]; a3 <= scopeIndex[3][1]; ++a3) {
                            for (uint64_t a4 = scopeIndex[4][0]; a4 <= scopeIndex[4][1]; ++a4) {
                                for (uint64_t a5 = scopeIndex[5][0]; a5 <= scopeIndex[5][1]; ++a5) {
                                    for (uint64_t a6 = scopeIndex[6][0]; a6 <= scopeIndex[6][1]; ++a6) {
                                        uint64_t inputOffset = a0 * inStrides[0] + a1 * inStrides[1] +
                                                               a2 * inStrides[2] + a3 * inStrides[3] +
                                                               a4 * inStrides[4] + a5 * inStrides[5] + a6;
                                        CastType_ tmpVal;
                                        if constexpr (std::is_same_v<T, bfloat16_t>) {
                                            tmpVal = __bfloat162float(inputGM[inputOffset]);
                                        } else if constexpr (std::is_same_v<T, float16_t>) {
                                            tmpVal = __half2float(inputGM[inputOffset]);
                                        } else {
                                            tmpVal = inputGM[inputOffset];
                                        }
                                        if (a6 < scopeIndex[6][1] / 2) {
                                            CastType_ tmpValFix = tmpVal - bias;
                                            CastType_ tmpTotal = total + tmpValFix;
                                            bias = (tmpTotal - total) - tmpValFix;
                                            total = tmpTotal;
                                        } else {
                                            CastType_ tmpValFix = tmpVal - bias2;
                                            CastType_ tmpTotal = total2 + tmpValFix;
                                            bias2 = (tmpTotal - total2) - tmpValFix;
                                            total2 = tmpTotal;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_SIXTEENTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimEight(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides, __ubuf__ int64_t* outStrides,
    __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads, __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    using CastType_ = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex[DIM]{0};
        int64_t outIndex[DIM]{0};
        uint64_t yIdx = idx;

        // 计算输入输出索引
        CalPos<DIM>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        uint64_t scopeIndex[DIM][2]; // 每个维度的padding范围
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalScope<DIM>(scopeIndex, inIndex, outIndex, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint64_t a0 = scopeIndex[0][0]; a0 <= scopeIndex[0][1]; ++a0) {
                for (uint64_t a1 = scopeIndex[1][0]; a1 <= scopeIndex[1][1]; ++a1) {
                    for (uint64_t a2 = scopeIndex[2][0]; a2 <= scopeIndex[2][1]; ++a2) {
                        for (uint64_t a3 = scopeIndex[3][0]; a3 <= scopeIndex[3][1]; ++a3) {
                            for (uint64_t a4 = scopeIndex[4][0]; a4 <= scopeIndex[4][1]; ++a4) {
                                for (uint64_t a5 = scopeIndex[5][0]; a5 <= scopeIndex[5][1]; ++a5) {
                                    for (uint64_t a6 = scopeIndex[6][0]; a6 <= scopeIndex[6][1]; ++a6) {
                                        for (uint64_t a7 = scopeIndex[7][0]; a7 <= scopeIndex[7][1]; ++a7) {
                                            uint64_t inputOffset = a0 * inStrides[0] + a1 * inStrides[1] +
                                                                   a2 * inStrides[2] + a3 * inStrides[3] +
                                                                   a4 * inStrides[4] + a5 * inStrides[5] +
                                                                   a6 * inStrides[6] + a7;
                                            CastType_ tmpVal;
                                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                                tmpVal = __bfloat162float(inputGM[inputOffset]);
                                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                                tmpVal = __half2float(inputGM[inputOffset]);
                                            } else {
                                                tmpVal = inputGM[inputOffset];
                                            }
                                            if (a7 < scopeIndex[7][1] / 2) {
                                                CastType_ tmpValFix = tmpVal - bias;
                                                CastType_ tmpTotal = total + tmpValFix;
                                                bias = (tmpTotal - total) - tmpValFix;
                                                total = tmpTotal;
                                            } else {
                                                CastType_ tmpValFix = tmpVal - bias2;
                                                CastType_ tmpTotal = total2 + tmpValFix;
                                                bias2 = (tmpTotal - total2) - tmpValFix;
                                                total2 = tmpTotal;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T>
__aicore__ inline void PadV3GradEdgeSimt<T>::Process()
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD_->dimNum;
    uint32_t outputSize = mTD_->outShape[0] * mTD_->outStride[0];
    if (outputSize == 0) {
        return;
    }

    // 快速除参数
    __ubuf__ uint64_t shifts[PAD_MAX_DIMS_NUM];
    __ubuf__ uint64_t magics[PAD_MAX_DIMS_NUM];
    // tiling data
    __ubuf__ int64_t inShapes[PAD_MAX_DIMS_NUM];
    __ubuf__ int64_t outShapes[PAD_MAX_DIMS_NUM];
    __ubuf__ int64_t inStrides[PAD_MAX_DIMS_NUM];
    __ubuf__ int64_t outStrides[PAD_MAX_DIMS_NUM];
    __ubuf__ int64_t leftPads[PAD_MAX_DIMS_NUM];
    __ubuf__ int64_t rightPads[PAD_MAX_DIMS_NUM];

    uint64_t m = 0, s = 0;
    for (uint32_t i = 0; i < mDimNum; ++i) {
        inShapes[i] = static_cast<int64_t>(mTD_->inShape[i]);
        outShapes[i] = static_cast<int64_t>(mTD_->outShape[i]);
        inStrides[i] = static_cast<int64_t>(mTD_->inStride[i]);
        outStrides[i] = static_cast<int64_t>(mTD_->outStride[i]);
        leftPads[i] = mTD_->leftPad[i];
        rightPads[i] = mTD_->rightPad[i];
        GetUintDivMagicAndShift(m, s, static_cast<uint64_t>(mTD_->outStride[i]));
        magics[i] = m;
        shifts[i] = s;
    }
    DataSyncBarrier<MemDsbT::UB>();

    // 饱和模式
    SetCtrlSpr<60, 60>(1);
    SetCtrlSpr<48, 48>(0);

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeEdgeDimOne<T, 1>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeEdgeDimTwo<T, 2>>(
            Simt::Dim3(EDGE_HALF_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeEdgeDimThree<T, 3>>(
            Simt::Dim3(EDGE_QUATER_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 4) {
        Simt::VF_CALL<SimtComputeEdgeDimFour<T, 4>>(
            Simt::Dim3(EDGE_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 5) {
        Simt::VF_CALL<SimtComputeEdgeDimFive<T, 5>>(
            Simt::Dim3(EDGE_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 6) {
        Simt::VF_CALL<SimtComputeEdgeDimSix<T, 6>>(
            Simt::Dim3(EDGE_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 7) {
        Simt::VF_CALL<SimtComputeEdgeDimSeven<T, 7>>(
            Simt::Dim3(EDGE_SIXTEENTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 8) {
        Simt::VF_CALL<SimtComputeEdgeDimEight<T, 8>>(
            Simt::Dim3(EDGE_SIXTEENTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    }
}

} // namespace PadV3Grad

#endif // PAD_V3_GRAD_EDGE_SIMT_H