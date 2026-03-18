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
 * \file 
 * \brief 
 */

#ifndef PADV3_GRAD_MIRROR_SIMT_H
#define PADV3_GRAD_MIRROR_SIMT_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "pad_v3_grad_struct.h"

constexpr int32_t MIRROR_THREAD_DIM = 2048;
constexpr int32_t MIRROR_HALF_THREAD_DIM = 1024;
constexpr int32_t MIRROR_QUATER_THREAD_DIM = 512;
constexpr int32_t MIRROR_EIGHTH_THREAD_DIM = 256;
constexpr int32_t MIRROR_SIXTEENTH_THREAD_DIM = 128;
// constexpr int8_t CONST3 = 3;

namespace PadV3Grad {
using namespace AscendC;

template <typename T, uint8_t KEY>
class PadV3GradMirrorSimt {
public:
    __aicore__ inline PadV3GradMirrorSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    template <typename U>
    __aicore__ inline void Process();

private:
    GlobalTensor<T> mInputGM_;
    GlobalTensor<T> mOutputGM_;
    uint32_t mBlockIdx_;               // 核号
    const PadV3GradACTilingData* mTD_; // tilingData
};
// template <typename U>
// struct IdxAndTimes {
//     U inGmIdx[CONST3]{0};
//     uint8_t cnt = 1;
// };

template <typename T, uint8_t KEY>
__aicore__ inline void PadV3GradMirrorSimt<T, KEY>::Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;

    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

// template <uint8_t DIM_NUM, typename U, typename GmOffsetType>
// __simt_callee__ __aicore__ void CalPos(
//     GmOffsetType yIdx, U* inIndex, U* outIndex, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
//     __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts)
// {
//     for (uint8_t i = 0; i < DIM_NUM - 1; i++) {
//         outIndex[i] = static_cast<U>(Simt::UintDiv(yIdx, magics[i], shifts[i])); // outIndex[i] = yIdx / outStrides[i];
//         yIdx -= outIndex[i] * outStrides[i];                                     // yIdx = yIdx % outStrides[i];
//     }
//     outIndex[DIM_NUM - 1] = yIdx;

//     // 当前输出位置再输入的索引
//     for (uint8_t i = 0; i < DIM_NUM; i++) {
//         inIndex[i] = outIndex[i] + leftPads[i];
//     }
// }

// template <uint8_t DIM_NUM, typename U>
// __simt_callee__ __aicore__ bool IsCut(U* inIndex, __ubuf__ U* inShapes)
// {
//     // 判断当前输入位置是否被裁剪
//     for (uint8_t i = 0; i < DIM_NUM; i++) {
//         if (inIndex[i] < 0 || inIndex[i] >= inShapes[i]) {
//             return true;
//         }
//     }
//     return false;
// }

template <uint8_t DIM_NUM, typename U>
__simt_callee__ __aicore__ void ReflectDimOffset(
    IdxAndTimes<U>* inIdxCnt, U* inIndex, U* outIndex, __ubuf__ U* inStrides, __ubuf__ U* outShapes,
    __ubuf__ U* leftPads, __ubuf__ U* rightPads)
{
    for (uint8_t i = 0; i < DIM_NUM; i++) {
        inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];
        if (outIndex[i] - 1 < leftPads[i] && outIndex[i] > 0) // left
        {
            // 计算该点该维度左pad在输入GM上的偏移
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (leftPads[i] - outIndex[i]) * inStrides[i];
            inIdxCnt[i].cnt++;
        }
        if (outShapes[i] - outIndex[i] - 1 <= rightPads[i] && outShapes[i] - outIndex[i] - 1 > 0) // right
        {
            // 计算该点该维度右pad在输入GM上的偏移
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 2) * inStrides[i];
            inIdxCnt[i].cnt++;
        }
    }
}

template <uint8_t DIM_NUM, typename U>
__simt_callee__ __aicore__ void SymmetricDimOffset(
    IdxAndTimes<U>* inIdxCnt, U* inIndex, U* outIndex, __ubuf__ U* inStrides, __ubuf__ U* outShapes,
    __ubuf__ U* leftPads, __ubuf__ U* rightPads)
{
    for (uint8_t i = 0; i < DIM_NUM; i++) {
        inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];
        if (outIndex[i] < leftPads[i]) {
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (leftPads[i] - outIndex[i] - 1) * inStrides[i];
            //  Std::abs(outIndex[i] - leftPads[i] + 1) * inStrides[i];
            inIdxCnt[i].cnt++;
        }
        if (outShapes[i] - outIndex[i] <= rightPads[i]) {
            inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 1) * inStrides[i];
            // (Simt::Abs(outIndex[i] - outShapes[i]) + outShapes[i] + leftPads[i] - 1) * inStrides[i]
            inIdxCnt[i].cnt++;
        }
    }
}


// template <typename T, typename CastType, typename GmOffsetType>
// __simt_callee__ __aicore__ void CopyOut(GmOffsetType idx, __gm__ volatile T* outputGM, CastType total)
// {
//     if constexpr (std::is_same_v<T, bfloat16_t>) {
//         outputGM[idx] = __float2bfloat16(total);
//     } else if constexpr (std::is_same_v<T, float16_t>) {
//         outputGM[idx] = __float2half(total);
//     } else {
//         outputGM[idx] = total;
//     }
// }

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];
        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType bias = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            CastType tmpVal;
            if constexpr (std::is_same_v<T, bfloat16_t>) {
                tmpVal = __bfloat162float(inputGM[a0Offset]);
            } else if constexpr (std::is_same_v<T, float16_t>) {
                tmpVal = __half2float(inputGM[a0Offset]);
            } else {
                tmpVal = inputGM[a0Offset];
            }
            CastType tmpValFix = tmpVal - bias;
            CastType tmpTotal = total + tmpValFix;
            bias = (tmpTotal - total) - tmpValFix;
            total = tmpTotal;
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        uint64_t yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = static_cast<uint64_t>(inIdxCnt[0].inGmIdx[a0]);
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + static_cast<uint64_t>(inIdxCnt[1].inGmIdx[a1]);
                CastType tmpVal;
                if constexpr (std::is_same_v<T, bfloat16_t>) {
                    tmpVal = __bfloat162float(inputGM[a1Offset]);
                } else if constexpr (std::is_same_v<T, float16_t>) {
                    tmpVal = __half2float(inputGM[a1Offset]);
                } else {
                    tmpVal = inputGM[a1Offset];
                }
                if (a1 < inIdxCnt[1].cnt / 2) {
                    CastType tmpValFix = tmpVal - bias;
                    CastType tmpTotal = total + tmpValFix;
                    bias = (tmpTotal - total) - tmpValFix;
                    total = tmpTotal;
                } else {
                    CastType tmpValFix = tmpVal - bias2;
                    CastType tmpTotal = total2 + tmpValFix;
                    bias2 = (tmpTotal - total2) - tmpValFix;
                    total2 = tmpTotal;
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                    if (inIdxCnt[2].inGmIdx[a2] < 0 || inIdxCnt[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                    CastType tmpVal;
                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                        tmpVal = __bfloat162float(inputGM[a2Offset]);
                    } else if constexpr (std::is_same_v<T, float16_t>) {
                        tmpVal = __half2float(inputGM[a2Offset]);
                    } else {
                        tmpVal = inputGM[a2Offset];
                    }
                    if (a2 < inIdxCnt[2].cnt / 2) {
                        CastType tmpValFix = tmpVal - bias;
                        CastType tmpTotal = total + tmpValFix;
                        bias = (tmpTotal - total) - tmpValFix;
                        total = tmpTotal;
                    } else {
                        CastType tmpValFix = tmpVal - bias2;
                        CastType tmpTotal = total2 + tmpValFix;
                        bias2 = (tmpTotal - total2) - tmpValFix;
                        total2 = tmpTotal;
                    }
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                    if (inIdxCnt[2].inGmIdx[a2] < 0 || inIdxCnt[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                        if (inIdxCnt[3].inGmIdx[a3] < 0 || inIdxCnt[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                        CastType tmpVal;
                        if constexpr (std::is_same_v<T, bfloat16_t>) {
                            tmpVal = __bfloat162float(inputGM[a3Offset]);
                        } else if constexpr (std::is_same_v<T, float16_t>) {
                            tmpVal = __half2float(inputGM[a3Offset]);
                        } else {
                            tmpVal = inputGM[a3Offset];
                        }
                        if (a3 < inIdxCnt[3].cnt / 2) {
                            CastType tmpValFix = tmpVal - bias;
                            CastType tmpTotal = total + tmpValFix;
                            bias = (tmpTotal - total) - tmpValFix;
                            total = tmpTotal;
                        } else {
                            CastType tmpValFix = tmpVal - bias2;
                            CastType tmpTotal = total2 + tmpValFix;
                            bias2 = (tmpTotal - total2) - tmpValFix;
                            total2 = tmpTotal;
                        }
                    }
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                    if (inIdxCnt[2].inGmIdx[a2] < 0 || inIdxCnt[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                        if (inIdxCnt[3].inGmIdx[a3] < 0 || inIdxCnt[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                        for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; a4++) {
                            if (inIdxCnt[4].inGmIdx[a4] < 0 || inIdxCnt[4].inGmIdx[a4] >= cutBounds[4]) {
                                continue;
                            }
                            GmOffsetType a4Offset = a3Offset + inIdxCnt[4].inGmIdx[a4];
                            CastType tmpVal;
                            if constexpr (std::is_same_v<T, bfloat16_t>) {
                                tmpVal = __bfloat162float(inputGM[a4Offset]);
                            } else if constexpr (std::is_same_v<T, float16_t>) {
                                tmpVal = __half2float(inputGM[a4Offset]);
                            } else {
                                tmpVal = inputGM[a4Offset];
                            }
                            if (a4 < inIdxCnt[4].cnt / 2) {
                                CastType tmpValFix = tmpVal - bias;
                                CastType tmpTotal = total + tmpValFix;
                                bias = (tmpTotal - total) - tmpValFix;
                                total = tmpTotal;
                            } else {
                                CastType tmpValFix = tmpVal - bias2;
                                CastType tmpTotal = total2 + tmpValFix;
                                bias2 = (tmpTotal - total2) - tmpValFix;
                                total2 = tmpTotal;
                            }
                        }
                    }
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorSix(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                    if (inIdxCnt[2].inGmIdx[a2] < 0 || inIdxCnt[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                        if (inIdxCnt[3].inGmIdx[a3] < 0 || inIdxCnt[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                        for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; a4++) {
                            if (inIdxCnt[4].inGmIdx[a4] < 0 || inIdxCnt[4].inGmIdx[a4] >= cutBounds[4]) {
                                continue;
                            }
                            GmOffsetType a4Offset = a3Offset + inIdxCnt[4].inGmIdx[a4];
                            for (uint8_t a5 = 0; a5 < inIdxCnt[5].cnt; a5++) {
                                if (inIdxCnt[5].inGmIdx[a5] < 0 || inIdxCnt[5].inGmIdx[a5] >= cutBounds[5]) {
                                    continue;
                                }
                                GmOffsetType a5Offset = a4Offset + inIdxCnt[5].inGmIdx[a5];
                                CastType tmpVal;
                                if constexpr (std::is_same_v<T, bfloat16_t>) {
                                    tmpVal = __bfloat162float(inputGM[a5Offset]);
                                } else if constexpr (std::is_same_v<T, float16_t>) {
                                    tmpVal = __half2float(inputGM[a5Offset]);
                                } else {
                                    tmpVal = inputGM[a5Offset];
                                }
                                if (a5 < inIdxCnt[5].cnt / 2) {
                                    CastType tmpValFix = tmpVal - bias;
                                    CastType tmpTotal = total + tmpValFix;
                                    bias = (tmpTotal - total) - tmpValFix;
                                    total = tmpTotal;
                                } else {
                                    CastType tmpValFix = tmpVal - bias2;
                                    CastType tmpTotal = total2 + tmpValFix;
                                    bias2 = (tmpTotal - total2) - tmpValFix;
                                    total2 = tmpTotal;
                                }
                            }
                        }
                    }
                }
            }
        }
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorSeven(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                    if (inIdxCnt[2].inGmIdx[a2] < 0 || inIdxCnt[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                        if (inIdxCnt[3].inGmIdx[a3] < 0 || inIdxCnt[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                        for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; a4++) {
                            if (inIdxCnt[4].inGmIdx[a4] < 0 || inIdxCnt[4].inGmIdx[a4] >= cutBounds[4]) {
                                continue;
                            }
                            GmOffsetType a4Offset = a3Offset + inIdxCnt[4].inGmIdx[a4];
                            for (uint8_t a5 = 0; a5 < inIdxCnt[5].cnt; a5++) {
                                if (inIdxCnt[5].inGmIdx[a5] < 0 || inIdxCnt[5].inGmIdx[a5] >= cutBounds[5]) {
                                    continue;
                                }
                                GmOffsetType a5Offset = a4Offset + inIdxCnt[5].inGmIdx[a5];
                                for (uint8_t a6 = 0; a6 < inIdxCnt[6].cnt; a6++) {
                                    if (inIdxCnt[6].inGmIdx[a6] < 0 || inIdxCnt[6].inGmIdx[a6] >= cutBounds[6]) {
                                        continue;
                                    }
                                    GmOffsetType a6Offset = a5Offset + inIdxCnt[6].inGmIdx[a6];
                                    CastType tmpVal;
                                    if constexpr (std::is_same_v<T, bfloat16_t>) {
                                        tmpVal = __bfloat162float(inputGM[a6Offset]);
                                    } else if constexpr (std::is_same_v<T, float16_t>) {
                                        tmpVal = __half2float(inputGM[a6Offset]);
                                    } else {
                                        tmpVal = inputGM[a6Offset];
                                    }
                                    if (a6 < inIdxCnt[6].cnt / 2) {
                                        CastType tmpValFix = tmpVal - bias;
                                        CastType tmpTotal = total + tmpValFix;
                                        bias = (tmpTotal - total) - tmpValFix;
                                        total = tmpTotal;
                                    } else {
                                        CastType tmpValFix = tmpVal - bias2;
                                        CastType tmpTotal = total2 + tmpValFix;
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
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t DIM_NUM, typename U, typename GmOffsetType, typename CastType, uint8_t KEY>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeMirrorEight(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GmOffsetType outputSize, uint32_t blockIdx, uint32_t blockNum,
    __ubuf__ U* inShapes, __ubuf__ U* outShapes, __ubuf__ U* inStrides, __ubuf__ U* outStrides, __ubuf__ U* leftPads,
    __ubuf__ U* rightPads, __ubuf__ GmOffsetType* magics, __ubuf__ GmOffsetType* shifts, __ubuf__ U* cutBounds)
{
    for (GmOffsetType idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        U outIndex[DIM_NUM]{0};
        U inIndex[DIM_NUM]{0};
        GmOffsetType yIdx = idx;

        // 计算输出索引
        CalPos<DIM_NUM, U, GmOffsetType>(yIdx, inIndex, outIndex, outStrides, leftPads, magics, shifts);

        // 在每一维上填充的个数（包括自身）及其偏移
        IdxAndTimes<U> inIdxCnt[DIM_NUM];

        if constexpr (KEY == 2) {
            ReflectDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        } else {
            SymmetricDimOffset<DIM_NUM, U>(inIdxCnt, inIndex, outIndex, inStrides, outShapes, leftPads, rightPads);
        }

        CastType total = 0;
        CastType total2 = 0;
        CastType bias = 0;  // 误差累计项
        CastType bias2 = 0; // 误差累计项
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
            if (inIdxCnt[0].inGmIdx[a0] < 0 || inIdxCnt[0].inGmIdx[a0] >= cutBounds[0]) {
                continue;
            }
            GmOffsetType a0Offset = inIdxCnt[0].inGmIdx[a0];
            for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                if (inIdxCnt[1].inGmIdx[a1] < 0 || inIdxCnt[1].inGmIdx[a1] >= cutBounds[1]) {
                    continue;
                }
                GmOffsetType a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                for (uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                    if (inIdxCnt[2].inGmIdx[a2] < 0 || inIdxCnt[2].inGmIdx[a2] >= cutBounds[2]) {
                        continue;
                    }
                    GmOffsetType a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                    for (uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                        if (inIdxCnt[3].inGmIdx[a3] < 0 || inIdxCnt[3].inGmIdx[a3] >= cutBounds[3]) {
                            continue;
                        }
                        GmOffsetType a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                        for (uint8_t a4 = 0; a4 < inIdxCnt[4].cnt; a4++) {
                            if (inIdxCnt[4].inGmIdx[a4] < 0 || inIdxCnt[4].inGmIdx[a4] >= cutBounds[4]) {
                                continue;
                            }
                            GmOffsetType a4Offset = a3Offset + inIdxCnt[4].inGmIdx[a4];
                            for (uint8_t a5 = 0; a5 < inIdxCnt[5].cnt; a5++) {
                                if (inIdxCnt[5].inGmIdx[a5] < 0 || inIdxCnt[5].inGmIdx[a5] >= cutBounds[5]) {
                                    continue;
                                }
                                GmOffsetType a5Offset = a4Offset + inIdxCnt[5].inGmIdx[a5];
                                for (uint8_t a6 = 0; a6 < inIdxCnt[6].cnt; a6++) {
                                    if (inIdxCnt[6].inGmIdx[a6] < 0 || inIdxCnt[6].inGmIdx[a6] >= cutBounds[6]) {
                                        continue;
                                    }
                                    GmOffsetType a6Offset = a5Offset + inIdxCnt[6].inGmIdx[a6];
                                    for (uint8_t a7 = 0; a7 < inIdxCnt[7].cnt; a7++) {
                                        if (inIdxCnt[7].inGmIdx[a7] < 0 || inIdxCnt[7].inGmIdx[a7] >= cutBounds[7]) {
                                            continue;
                                        }
                                        GmOffsetType a7Offset = a6Offset + inIdxCnt[7].inGmIdx[a7];
                                        CastType tmpVal;
                                        if constexpr (std::is_same_v<T, bfloat16_t>) {
                                            tmpVal = __bfloat162float(inputGM[a7Offset]);
                                        } else if constexpr (std::is_same_v<T, float16_t>) {
                                            tmpVal = __half2float(inputGM[a7Offset]);
                                        } else {
                                            tmpVal = inputGM[a7Offset];
                                        }
                                        if (a7 < inIdxCnt[7].cnt / 2) {
                                            CastType tmpValFix = tmpVal - bias;
                                            CastType tmpTotal = total + tmpValFix;
                                            bias = (tmpTotal - total) - tmpValFix;
                                            total = tmpTotal;
                                        } else {
                                            CastType tmpValFix = tmpVal - bias2;
                                            CastType tmpTotal = total2 + tmpValFix;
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
        CopyOut<T, CastType, GmOffsetType>(idx, outputGM, total + total2);
    }
}

template <typename T, uint8_t KEY>
template <typename U>
__aicore__ inline void PadV3GradMirrorSimt<T, KEY>::Process()
{
    using CastType = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;
    using GmOffsetType = std::conditional_t<std::is_same_v<U, int64_t>, uint64_t, uint32_t>;

    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    GmOffsetType outputSize = 1;
    for (uint8_t i = 0; i < mTD_->dimNum; i++) {
        outputSize *= mTD_->outShape[i];
    }

    if (outputSize == 0) {
        return;
    }
    // 快速除参数
    __ubuf__ GmOffsetType magics[PAD_MAX_DIMS_NUM];
    __ubuf__ GmOffsetType shifts[PAD_MAX_DIMS_NUM];
    // tiling data
    __ubuf__ U inShapes[PAD_MAX_DIMS_NUM];
    __ubuf__ U outShapes[PAD_MAX_DIMS_NUM];
    __ubuf__ U inStrides[PAD_MAX_DIMS_NUM];
    __ubuf__ U outStrides[PAD_MAX_DIMS_NUM];
    __ubuf__ U leftPads[PAD_MAX_DIMS_NUM];
    __ubuf__ U rightPads[PAD_MAX_DIMS_NUM];
    // 裁剪边界
    __ubuf__ U cutBounds[PAD_MAX_DIMS_NUM];

    GmOffsetType m = 0, s = 0;
    for (int i = 0; i < mTD_->dimNum; i++) {
        inShapes[i] = static_cast<U>(mTD_->inShape[i]);
        outShapes[i] = static_cast<U>(mTD_->outShape[i]);
        inStrides[i] = static_cast<U>(mTD_->inStride[i]);
        outStrides[i] = static_cast<U>(mTD_->outStride[i]);
        leftPads[i] = mTD_->leftPad[i];
        rightPads[i] = mTD_->rightPad[i];

        GetUintDivMagicAndShift(m, s, static_cast<GmOffsetType>(mTD_->outStride[i]));
        magics[i] = m;
        shifts[i] = s;

        cutBounds[i] = static_cast<U>(mTD_->inShape[i]) * static_cast<U>(mTD_->inStride[i]);
    }

    // 饱和模式
    SetCtrlSpr<60, 60>(1);
    SetCtrlSpr<48, 48>(0);

    if (mTD_->dimNum == 1) {
        // AscendC::printf("[circular_simt.h] mBlockIdx: %d, inShape[0]: %d\n", mBlockIdx_, mTD_->inShape[0]);
        // AscendC::printf("[circular_simt.h] mBlockIdx: %d, outShape[0]: %d\n", mBlockIdx_, mTD_->outShape[0]);
        // AscendC::printf("[circular_simt.h] mBlockIdx: %d, inStride[0]: %d\n", mBlockIdx_, mTD_->inStride[0]);
        // AscendC::printf("[circular_simt.h] mBlockIdx: %d, outStride[0]: %d\n", mBlockIdx_, mTD_->outStride[0]);
        // AscendC::printf("[circular_simt.h] mBlockIdx: %d, leftPad[0]: %d\n", mBlockIdx_, mTD_->leftPad[0]);
        // AscendC::printf("[circular_simt.h] mBlockIdx: %d, rightPad[0]: %d\n", mBlockIdx_, mTD_->rightPad[0]);

        Simt::VF_CALL<SimtComputeMirrorOne<T, 1, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 2) {
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inShape[0]: %d, inShape[1]: %d\n", mBlockIdx_, mTD_->inShape[0],
        //     mTD_->inShape[1]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outShape[0]: %d, outShape[1]: %d\n", mBlockIdx_, mTD_->outShape[0],
        //     mTD_->outShape[1]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inStride[0]: %d, inStride[1]: %d\n", mBlockIdx_, mTD_->inStride[0],
        //     mTD_->inStride[1]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outStride[0]: %d, outStride[1]: %d\n", mBlockIdx_, mTD_->outStride[0],
        //     mTD_->outStride[1]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, leftPad[0]: %d, leftPad[1]: %d\n", mBlockIdx_, mTD_->leftPad[0],
        //     mTD_->leftPad[1]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, rightPad[0]: %d, rightPad[1]: %d\n", mBlockIdx_, mTD_->rightPad[0],
        //     mTD_->rightPad[1]);

        Simt::VF_CALL<SimtComputeMirrorTwo<T, 2, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 3) {
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inShape[0]: %d, inShape[1]: %d, inShape[2]: %d\n", mBlockIdx_,
        //     mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outShape[0]: %d, outShape[1]: %d, outShape[2]: %d\n", mBlockIdx_,
        //     mTD_->outShape[0], mTD_->outShape[1], mTD_->outShape[2]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inStride[0]: %d, inStride[1]: %d, inStride[2]: %d\n", mBlockIdx_,
        //     mTD_->inStride[0], mTD_->inStride[1], mTD_->inStride[2]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outStride[0]: %d, outStride[1]: %d, outStride[2]: %d\n", mBlockIdx_,
        //     mTD_->outStride[0], mTD_->outStride[1], mTD_->outStride[2]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, leftPad[0]: %d, leftPad[1]: %d, leftPad[2]: %d\n", mBlockIdx_,
        //     mTD_->leftPad[0], mTD_->leftPad[1], mTD_->leftPad[2]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, rightPad[0]: %d, rightPad[1]: %d, rightPad[2]: %d\n", mBlockIdx_,
        //     mTD_->rightPad[0], mTD_->rightPad[1], mTD_->rightPad[2]);

        Simt::VF_CALL<SimtComputeMirrorThree<T, 3, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 4) {
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inShape[0]: %d, inShape[1]: %d, inShape[2]: %d, inShape[3]: %d\n",
        //     mBlockIdx_, mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2], mTD_->inShape[3]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outShape[0]: %d, outShape[1]: %d, outShape[2]: %d, outShape[3]: %d\n",
        //     mBlockIdx_, mTD_->outShape[0], mTD_->outShape[1], mTD_->outShape[2], mTD_->outShape[3]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inStride[0]: %d, inStride[1]: %d, inStride[2]: %d, inStride[3]: %d\n",
        //     mBlockIdx_, mTD_->inStride[0], mTD_->inStride[1], mTD_->inStride[2], mTD_->inStride[3]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outStride[0]: %d, outStride[1]: %d, outStride[2]: %d, outStride[3]:
        //     %d\n", mBlockIdx_, mTD_->outStride[0], mTD_->outStride[1], mTD_->outStride[2], mTD_->outStride[3]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, leftPad[0]: %d, leftPad[1]: %d, leftPad[2]: %d, leftPad[3]: %d\n",
        //     mBlockIdx_, mTD_->leftPad[0], mTD_->leftPad[1], mTD_->leftPad[2], mTD_->leftPad[3]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, rightPad[0]: %d, rightPad[1]: %d, rightPad[2]: %d, rightPad[3]: %d\n",
        //     mBlockIdx_, mTD_->rightPad[0], mTD_->rightPad[1], mTD_->rightPad[2], mTD_->rightPad[3]);

        Simt::VF_CALL<SimtComputeMirrorFour<T, 4, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 5) {
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inShape[0]: %d, inShape[1]: %d, inShape[2]: %d, inShape[3]: %d, "
        //     "inShape[4]: %d\n",
        //     mBlockIdx_, mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2], mTD_->inShape[3], mTD_->inShape[4]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outShape[0]: %d, outShape[1]: %d, outShape[2]: %d, outShape[3]: %d, "
        //     "outShape[4]: %d\n",
        //     mBlockIdx_, mTD_->outShape[0], mTD_->outShape[1], mTD_->outShape[2], mTD_->outShape[3],
        //     mTD_->outShape[4]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, inStride[0]: %d, inStride[1]: %d, inStride[2]: %d, inStride[3]: %d, "
        //     "inStride[4]: %d\n",
        //     mBlockIdx_, mTD_->inStride[0], mTD_->inStride[1], mTD_->inStride[2], mTD_->inStride[3],
        //     mTD_->inStride[4]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, outStride[0]: %d, outStride[1]: %d, outStride[2]: %d, outStride[3]: %d,
        //     " "outStride[4]: %d\n", mBlockIdx_, mTD_->outStride[0], mTD_->outStride[1], mTD_->outStride[2],
        //     mTD_->outStride[3], mTD_->outStride[4]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, leftPad[0]: %d, leftPad[1]: %d, leftPad[2]: %d, leftPad[3]: %d, "
        //     "leftPad[4]: %d\n",
        //     mBlockIdx_, mTD_->leftPad[0], mTD_->leftPad[1], mTD_->leftPad[2], mTD_->leftPad[3], mTD_->leftPad[4]);
        // AscendC::printf(
        //     "[circular_simt.h] mBlockIdx: %d, rightPad[0]: %d, rightPad[1]: %d, rightPad[2]: %d, rightPad[3]: %d, "
        //     "rightPad[4]: %d\n",
        //     mBlockIdx_, mTD_->rightPad[0], mTD_->rightPad[1], mTD_->rightPad[2], mTD_->rightPad[3],
        //     mTD_->rightPad[4]);
        Simt::VF_CALL<SimtComputeMirrorFive<T, 5, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 6) {
        Simt::VF_CALL<SimtComputeMirrorSix<T, 6, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 7) {
        Simt::VF_CALL<SimtComputeMirrorSeven<T, 7, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    } else if (mTD_->dimNum == 8) {
        Simt::VF_CALL<SimtComputeMirrorEight<T, 8, U, GmOffsetType, CastType, KEY>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, inShapes, outShapes,
            inStrides, outStrides, leftPads, rightPads, magics, shifts, cutBounds);
    }
}

} // namespace PadV3Grad
#endif
