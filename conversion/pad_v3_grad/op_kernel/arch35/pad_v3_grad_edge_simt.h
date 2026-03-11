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

constexpr int8_t CONST3 = 3;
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

struct IdxAndTimes {
    uint64_t inGmIdx[CONST3][2];
    uint8_t cnt = 1;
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
__simt_callee__ __aicore__ void CalPos(
    uint64_t yIdx, int64_t* inIndex, int64_t* outIndex, __ubuf__ int64_t* outStrides, __ubuf__ int64_t* leftPads,
    __ubuf__ uint64_t* magics, __ubuf__ uint64_t* shifts)
{
    for (uint8_t i = 0; i < DIM - 1; i++) {
        outIndex[i] = Simt::UintDiv(yIdx, magics[i], shifts[i]);
        yIdx -= outIndex[i] * outStrides[i];
    }
    outIndex[DIM - 1] = yIdx;
    // 计算当前输出位置在输入的索引
    for (uint8_t i = 0; i < DIM; i++) {
        inIndex[i] = outIndex[i] + leftPads[i];
    }
}

template <uint8_t DIM>
__simt_callee__ __aicore__ bool IsCut(int64_t* inIndex, __ubuf__ int64_t* inShapes)
{
    // 判断该点是否被裁剪
    for (uint8_t i = 0; i < DIM; i++) {
        if (inIndex[i] < 0 || inIndex[i] >= inShapes[i]) {
            return true;
        }
    }
    return false;
}

template <uint8_t DIM>
__simt_callee__ __aicore__ void CalCandiate(
    IdxAndTimes* inIdxCnt, int64_t* inIndex, int64_t* outIndex, __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads,
    __ubuf__ int64_t* outShapes)
{
    for (uint8_t i = 0; i < DIM; i++) {
        inIdxCnt[i].inGmIdx[0][0] = inIndex[i]; // in
        inIdxCnt[i].inGmIdx[0][1] = inIndex[i];
        if (leftPads[i] > 0 && outIndex[i] == 0) {
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][0] = 0;
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][1] = leftPads[i] - 1;
            inIdxCnt[i].cnt++;
        }
        if (rightPads[i] > 0 && outIndex[i] == outShapes[i] - 1) {
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][0] = outShapes[i] + leftPads[i];
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][1] = inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][0] + rightPads[i] - 1;
            inIdxCnt[i].cnt++;
        }
    }
}

template <typename T, typename CastType_>
__simt_callee__ __aicore__ void CopyOut(uint64_t idx, __gm__ volatile T* outputGM, CastType_ total)
{
    if constexpr (std::is_same_v<T, bfloat16_t>) {
        outputGM[idx] = __float2bfloat16(total);
    } else if constexpr (std::is_same_v<T, float16_t>) {
        outputGM[idx] = __float2half(total);
    } else {
        outputGM[idx] = total;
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ bias = 0; // 误差累计项
            CastType_ total2 = 0;
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    CastType_ tmpVal;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        tmpVal = __bfloat162float(inputGM[a0Offset]);
                    } else if constexpr (std::is_same_v<T, float16_t>) {
                        tmpVal = __half2float(inputGM[a0Offset]);
                    } else {
                        tmpVal = inputGM[a0Offset];
                    }
                    if (b0 < end0 / 2) {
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ bias = 0; // 误差累计项
            CastType_ total2 = 0;
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            CastType_ tmpVal;
                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                tmpVal = __bfloat162float(inputGM[a1Offset]);
                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                tmpVal = __half2float(inputGM[a1Offset]);
                            } else {
                                tmpVal = inputGM[a1Offset];
                            }
                            if (b1 < end1 / 2) {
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; ++a2) {
                                uint64_t start2 = inIdxCnt[2].inGmIdx[a2][0];
                                uint64_t end2 = inIdxCnt[2].inGmIdx[a2][1];
                                for (uint64_t b2 = start2; b2 <= end2; ++b2) {
                                    uint64_t a2Offset = a1Offset + b2 * inStrides[2];
                                    CastType_ tmpVal;
                                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                                        tmpVal = __bfloat162float(inputGM[a2Offset]);
                                    } else if constexpr (std::is_same_v<T, float16_t>) {
                                        tmpVal = __half2float(inputGM[a2Offset]);
                                    } else {
                                        tmpVal = inputGM[a2Offset];
                                    }
                                    if (b2 < end2 / 2) {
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; ++a2) {
                                uint64_t start2 = inIdxCnt[2].inGmIdx[a2][0];
                                uint64_t end2 = inIdxCnt[2].inGmIdx[a2][1];
                                for (uint64_t b2 = start2; b2 <= end2; ++b2) {
                                    uint64_t a2Offset = a1Offset + b2 * inStrides[2];
                                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; ++a3) {
                                        uint64_t start3 = inIdxCnt[3].inGmIdx[a3][0];
                                        uint64_t end3 = inIdxCnt[3].inGmIdx[a3][1];
                                        for (uint64_t b3 = start3; b3 <= end3; ++b3) {
                                            uint64_t a3Offset = a2Offset + b3 * inStrides[3];
                                            CastType_ tmpVal;
                                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                                tmpVal = __bfloat162float(inputGM[a3Offset]);
                                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                                tmpVal = __half2float(inputGM[a3Offset]);
                                            } else {
                                                tmpVal = inputGM[a3Offset];
                                            }
                                            if (b3 < end3 / 2) {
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; ++a2) {
                                uint64_t start2 = inIdxCnt[2].inGmIdx[a2][0];
                                uint64_t end2 = inIdxCnt[2].inGmIdx[a2][1];
                                for (uint64_t b2 = start2; b2 <= end2; ++b2) {
                                    uint64_t a2Offset = a1Offset + b2 * inStrides[2];
                                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; ++a3) {
                                        uint64_t start3 = inIdxCnt[3].inGmIdx[a3][0];
                                        uint64_t end3 = inIdxCnt[3].inGmIdx[a3][1];
                                        for (uint64_t b3 = start3; b3 <= end3; ++b3) {
                                            uint64_t a3Offset = a2Offset + b3 * inStrides[3];
                                            for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; ++a4) {
                                                uint64_t start4 = inIdxCnt[4].inGmIdx[a4][0];
                                                uint64_t end4 = inIdxCnt[4].inGmIdx[a4][1];
                                                for (uint64_t b4 = start4; b4 <= end4; ++b4) {
                                                    uint64_t a4Offset = a3Offset + b4 * inStrides[4];
                                                    CastType_ tmpVal;
                                                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                                                        tmpVal = __bfloat162float(inputGM[a4Offset]);
                                                    } else if constexpr (std::is_same_v<T, float16_t>) {
                                                        tmpVal = __half2float(inputGM[a4Offset]);
                                                    } else {
                                                        tmpVal = inputGM[a4Offset];
                                                    }
                                                    if (b4 < end4 / 2) {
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; ++a2) {
                                uint64_t start2 = inIdxCnt[2].inGmIdx[a2][0];
                                uint64_t end2 = inIdxCnt[2].inGmIdx[a2][1];
                                for (uint64_t b2 = start2; b2 <= end2; ++b2) {
                                    uint64_t a2Offset = a1Offset + b2 * inStrides[2];
                                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; ++a3) {
                                        uint64_t start3 = inIdxCnt[3].inGmIdx[a3][0];
                                        uint64_t end3 = inIdxCnt[3].inGmIdx[a3][1];
                                        for (uint64_t b3 = start3; b3 <= end3; ++b3) {
                                            uint64_t a3Offset = a2Offset + b3 * inStrides[3];
                                            for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; ++a4) {
                                                uint64_t start4 = inIdxCnt[4].inGmIdx[a4][0];
                                                uint64_t end4 = inIdxCnt[4].inGmIdx[a4][1];
                                                for (uint64_t b4 = start4; b4 <= end4; ++b4) {
                                                    uint64_t a4Offset = a3Offset + b4 * inStrides[4];
                                                    for (uint8_t a5 = 0; a5 < inIdxCnt[5].cnt; ++a5) {
                                                        uint64_t start5 = inIdxCnt[5].inGmIdx[a5][0];
                                                        uint64_t end5 = inIdxCnt[5].inGmIdx[a5][1];
                                                        for (uint64_t b5 = start5; b5 <= end5; ++b5) {
                                                            uint64_t a5Offset = a4Offset + b5 * inStrides[5];
                                                            CastType_ tmpVal;
                                                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                                                tmpVal = __bfloat162float(inputGM[a5Offset]);
                                                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                                                tmpVal = __half2float(inputGM[a5Offset]);
                                                            } else {
                                                                tmpVal = inputGM[a5Offset];
                                                            }
                                                            if (b5 < end5 / 2) {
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
                        }
                    }
                }
            }
            CopyOut<T, CastType_>(idx, outputGM, total + total2);
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimSeven(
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; ++a2) {
                                uint64_t start2 = inIdxCnt[2].inGmIdx[a2][0];
                                uint64_t end2 = inIdxCnt[2].inGmIdx[a2][1];
                                for (uint64_t b2 = start2; b2 <= end2; ++b2) {
                                    uint64_t a2Offset = a1Offset + b2 * inStrides[2];
                                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; ++a3) {
                                        uint64_t start3 = inIdxCnt[3].inGmIdx[a3][0];
                                        uint64_t end3 = inIdxCnt[3].inGmIdx[a3][1];
                                        for (uint64_t b3 = start3; b3 <= end3; ++b3) {
                                            uint64_t a3Offset = a2Offset + b3 * inStrides[3];
                                            for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; ++a4) {
                                                uint64_t start4 = inIdxCnt[4].inGmIdx[a4][0];
                                                uint64_t end4 = inIdxCnt[4].inGmIdx[a4][1];
                                                for (uint64_t b4 = start4; b4 <= end4; ++b4) {
                                                    uint64_t a4Offset = a3Offset + b4 * inStrides[4];
                                                    for (uint8_t a5 = 0; a5 < inIdxCnt[5].cnt; ++a5) {
                                                        uint64_t start5 = inIdxCnt[5].inGmIdx[a5][0];
                                                        uint64_t end5 = inIdxCnt[5].inGmIdx[a5][1];
                                                        for (uint64_t b5 = start5; b5 <= end5; ++b5) {
                                                            uint64_t a5Offset = a4Offset + b5 * inStrides[5];
                                                            for (uint8_t a6 = 0; a6 < inIdxCnt[6].cnt; ++a6) {
                                                                uint64_t start6 = inIdxCnt[6].inGmIdx[a6][0];
                                                                uint64_t end6 = inIdxCnt[6].inGmIdx[a6][1];
                                                                for (uint64_t b6 = start6; b6 <= end6; ++b6) {
                                                                    uint64_t a6Offset = a5Offset + b6 * inStrides[6];
                                                                    CastType_ tmpVal;
                                                                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                                                                        tmpVal = __bfloat162float(inputGM[a6Offset]);
                                                                    } else if constexpr (std::is_same_v<T, float16_t>) {
                                                                        tmpVal = __half2float(inputGM[a6Offset]);
                                                                    } else {
                                                                        tmpVal = inputGM[a6Offset];
                                                                    }
                                                                    if (b6 < end6 / 2) {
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
__simt_vf__ LAUNCH_BOUND(EDGE_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeEdgeDimEight(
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

        IdxAndTimes inIdxCnt[DIM];
        if (IsCut<DIM>(inIndex, inShapes)) {
            outputGM[idx] = 0;
        } else {
            CalCandiate<DIM>(inIdxCnt, inIndex, outIndex, leftPads, rightPads, outShapes);

            CastType_ total = 0;
            CastType_ total2 = 0;
            CastType_ bias = 0;  // 误差累计项
            CastType_ bias2 = 0; // 误差累计项
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; ++a0) {
                uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
                uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
                for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                    uint64_t a0Offset = b0 * inStrides[0];
                    for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; ++a1) {
                        uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                        uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                        for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                            uint64_t a1Offset = a0Offset + b1 * inStrides[1];
                            for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; ++a2) {
                                uint64_t start2 = inIdxCnt[2].inGmIdx[a2][0];
                                uint64_t end2 = inIdxCnt[2].inGmIdx[a2][1];
                                for (uint64_t b2 = start2; b2 <= end2; ++b2) {
                                    uint64_t a2Offset = a1Offset + b2 * inStrides[2];
                                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; ++a3) {
                                        uint64_t start3 = inIdxCnt[3].inGmIdx[a3][0];
                                        uint64_t end3 = inIdxCnt[3].inGmIdx[a3][1];
                                        for (uint64_t b3 = start3; b3 <= end3; ++b3) {
                                            uint64_t a3Offset = a2Offset + b3 * inStrides[3];
                                            for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; ++a4) {
                                                uint64_t start4 = inIdxCnt[4].inGmIdx[a4][0];
                                                uint64_t end4 = inIdxCnt[4].inGmIdx[a4][1];
                                                for (uint64_t b4 = start4; b4 <= end4; ++b4) {
                                                    uint64_t a4Offset = a3Offset + b4 * inStrides[4];
                                                    for (uint8_t a5 = 0; a5 < inIdxCnt[5].cnt; ++a5) {
                                                        uint64_t start5 = inIdxCnt[5].inGmIdx[a5][0];
                                                        uint64_t end5 = inIdxCnt[5].inGmIdx[a5][1];
                                                        for (uint64_t b5 = start5; b5 <= end5; ++b5) {
                                                            uint64_t a5Offset = a4Offset + b5 * inStrides[5];
                                                            for (uint8_t a6 = 0; a6 < inIdxCnt[6].cnt; ++a6) {
                                                                uint64_t start6 = inIdxCnt[6].inGmIdx[a6][0];
                                                                uint64_t end6 = inIdxCnt[6].inGmIdx[a6][1];
                                                                for (uint64_t b6 = start6; b6 <= end6; ++b6) {
                                                                    uint64_t a6Offset = a5Offset + b6 * inStrides[6];
                                                                    for (uint8_t a7 = 0; a7 < inIdxCnt[7].cnt; ++a7) {
                                                                        uint64_t start7 = inIdxCnt[7].inGmIdx[a7][0];
                                                                        uint64_t end7 = inIdxCnt[7].inGmIdx[a7][1];
                                                                        for (uint64_t b7 = start7; b7 <= end7; ++b7) {
                                                                            uint64_t a7Offset =
                                                                                a6Offset + b7 * inStrides[7];
                                                                            CastType_ tmpVal;
                                                                            if constexpr (std::is_same_v<
                                                                                              T, bfloat16_t>) {
                                                                                tmpVal =
                                                                                    __bfloat162float(inputGM[a7Offset]);
                                                                            } else if constexpr (std::is_same_v<
                                                                                                     T, float16_t>) {
                                                                                tmpVal =
                                                                                    __half2float(inputGM[a7Offset]);
                                                                            } else {
                                                                                tmpVal = inputGM[a7Offset];
                                                                            }
                                                                            if (b7 < end7 / 2) {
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
            Simt::Dim3(EDGE_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    } else if (mDimNum == 8) {
        Simt::VF_CALL<SimtComputeEdgeDimEight<T, 8>>(
            Simt::Dim3(EDGE_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts);
    }
}

} // namespace PadV3Grad

#endif // PAD_V3_GRAD_EDGE_SIMT_H