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
 * \file pad_grad_mirror_simt.h
 * \brief pad_grad_mirror_simt.h
 */

#ifndef PAD_GRAD_MIRROR_SIMT_H
#define PAD_GRAD_MIRROR_SIMT_H

#include "kernel_operator.h"
#include "pad_v3_grad_struct.h"
#include "simt_api/asc_bf16.h"

constexpr int32_t MIRROR_THREAD_DIM = 2048;
constexpr int32_t MIRROR_HALF_THREAD_DIM = 1024;
constexpr int32_t MIRROR_QUATER_THREAD_DIM = 512;
constexpr int32_t MIRROR_EIGHTH_THREAD_DIM = 256;

namespace PadV3Grad {
using namespace AscendC;
static constexpr uint8_t CONST3 = 3;

template <typename T, int32_t KEY>
class PadGradMirrorSimt {
public:
    __aicore__ inline PadGradMirrorSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM_;
    GlobalTensor<T> mOutputGM_;

    uint32_t mBlockIdx_;
    const PadV3GradACTilingData* mTD_;
    static constexpr bool IS_REFLECT = (KEY / 1000) % 10 == 1;
};

template <typename T, int32_t KEY>
__aicore__ inline void PadGradMirrorSimt<T, KEY>::Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;
    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T, bool IS_REFLECT>  // U：int类型
__simt_vf__ LAUNCH_BOUND(MIRROR_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum, uint32_t inShape0,
    int32_t left0, int32_t right0)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };

    using CastType = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex0 = idx + left0;

        IdxAndTimes inIdxCnt;
        if constexpr (IS_REFLECT) {
            if (inIndex0 < 0 || inIndex0 >= static_cast<int32_t>(inShape0)) // 判断该点是否被裁剪
            {
                outputGM[idx] = 0;
            } else {
                inIdxCnt.inGmIdx[0] = inIndex0; // in
                if (idx - 1 < static_cast<uint32_t>(left0) && idx > 0) // left 该点该维度被左pad需要
                {
                    // 计算该点该维度左pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = Simt::Abs(static_cast<int32_t>(idx) - left0);  // 支持的数据类型为int32_t、int64_t、half、float。
                    inIdxCnt.cnt++;
                }
                if (outputSize - idx - 1 <= right0 && outputSize - idx - 1 > 0) // right 该点该维度被右pad需要
                {
                    // 计算该点该维度右pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = 2 * outputSize - idx + left0 - 2;  //Simt::Abs(idx - outputSize + 1) + outputSize + left0 - 1 = 2 * outputSize - idx + left0 - 2
                    inIdxCnt.cnt++;
                }
            }
        } else {                                      // symmetric
            if (inIndex0 < 0 || inIndex0 >= inShape0) // 判断该点是否被裁剪
            {
                outputGM[idx] = 0;
            } else {
                inIdxCnt.inGmIdx[0] = inIndex0; // in
                if (idx < left0)                // left
                {
                    // 计算该点该维度左pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = Simt::Abs(int32_t(idx) - int32_t(left0) + 1);
                    inIdxCnt.cnt++;
                }
                if (outputSize - idx <= right0) // right
                {
                    // 计算该点该维度右pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = 2 * outputSize - idx + left0 - 1;  // Simt::Abs(idx - outputSize) + outputSize + left0 - 1 = 2 * outputSize - idx + left0 - 1
                    inIdxCnt.cnt++;
                }
            }
        }
        CastType total = 0; // 梯度累加溢出情况是合理的
        for (uint8_t a0 = 0; a0 < inIdxCnt.cnt; a0++) {
            uint32_t a0Offset = inIdxCnt.inGmIdx[a0];
            if (std::is_same_v<T, bfloat16_t>) {
                total += __bfloat162float(inputGM[a0Offset]);
            } else if (std::is_same_v<T, float16_t>) {
                total += __half2float(inputGM[a0Offset]);
            } else {
                total += inputGM[a0Offset];
            }
        }
        if (std::is_same_v<T, bfloat16_t>) {
            outputGM[idx] = __float2bfloat16(total);
        } else if (std::is_same_v<T, float16_t>) {
            outputGM[idx] = __float2half(total);
        } else {
            outputGM[idx] = total;
        }
    }
} // need: leftPad, inShape, inStride, outputSize(outStride, outShape)

// reflect/symmetric
template <typename T, int32_t DIM, bool IS_REFLECT>
__simt_vf__ LAUNCH_BOUND(MIRROR_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t s0, __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides,
    __ubuf__ int64_t* outStrides, __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    using CastType = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t yIdx = idx; // 保留 idx, yIdx 参与计算
        int32_t inIndex[DIM]{0};
        int32_t outIndex[DIM]{0};

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0); // 计算输出索引
        outIndex[1] = yIdx - outIndex[0] * outStrides[0];

        inIndex[0] = outIndex[0] + leftPads[0]; // 当前输出位置在输入的索引
        inIndex[1] = outIndex[1] + leftPads[1];

        if (inIndex[0] < 0 || inIndex[0] >= inShapes[0] || // 判断该点是否被裁剪
            inIndex[1] < 0 || inIndex[1] >= inShapes[1]) {
            outputGM[idx] = 0;
        } else {
            IdxAndTimes inIdxCnt[DIM];
            if constexpr (IS_REFLECT) {
                for (uint8_t i = 0; i < DIM; i++) {
                    // 在每一维上填充的个数（包括自身in）和偏移
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];  // in
                    if (outIndex[i] - 1 < leftPads[i] && outIndex[i] > 0) // left
                    {
                        // 计算该点该维度左pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i]) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] - 1 <= rightPads[i] &&
                        outShapes[i] - outIndex[i] - 1 > 0) // right
                    {
                        // 计算该点该维度右pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 2) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i] + 1) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 2
                        inIdxCnt[i].cnt++;
                    }
                }
            } else { // symmetric
                for (uint8_t i = 0; i < DIM; i++) {
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i]; // in
                    if (outIndex[i] < leftPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i] + 1) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] <= rightPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 1) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i]) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 1
                        inIdxCnt[i].cnt++;
                    }
                }
            }
            CastType total = 0; // 梯度累加溢出情况是合理的
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    if (std::is_same_v<T, bfloat16_t>) {
                        total += __bfloat162float(inputGM[a1Offset]);
                    } else if (std::is_same_v<T, float16_t>) {
                        total += __half2float(inputGM[a1Offset]);
                    } else {
                        total += inputGM[a1Offset];
                    }
                }
            }
            if (std::is_same_v<T, bfloat16_t>) {
                outputGM[idx] = __float2bfloat16(total);
            } else if (std::is_same_v<T, float16_t>) {
                outputGM[idx] = __float2half(total);
            } else {
                outputGM[idx] = total;
            }
        }
    }
} // need: leftPad, inShape, inStride, outputSize(outStride, outShape)

template <typename T, int32_t DIM, bool IS_REFLECT>
__simt_vf__ LAUNCH_BOUND(MIRROR_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t m1, uint32_t s0, uint32_t s1, __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides,
    __ubuf__ int64_t* outStrides, __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    using CastType = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t yIdx = idx; // 保留 idx, yIdx 参与计算
        int32_t inIndex[DIM]{0};
        int32_t outIndex[DIM]{0};

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0); // 计算输出索引
        yIdx -= outIndex[0] * outStrides[0];
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        outIndex[2] = yIdx - outIndex[1] * outStrides[1];

        inIndex[0] = outIndex[0] + leftPads[0]; // 当前输出位置在输入的索引
        inIndex[1] = outIndex[1] + leftPads[1];
        inIndex[2] = outIndex[2] + leftPads[2];

        if (inIndex[0] < 0 || inIndex[0] >= inShapes[0] || // 判断该点是否被裁剪
            inIndex[1] < 0 || inIndex[1] >= inShapes[1] ||
            inIndex[2] < 0 || inIndex[2] >= inShapes[2]) {
            outputGM[idx] = 0;
        } else {
            IdxAndTimes inIdxCnt[DIM];
            if constexpr (IS_REFLECT) {
                for (uint8_t i = 0; i < DIM; i++) {
                    // 在每一维上填充的个数（包括自身in）和偏移
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];  // in
                    if (outIndex[i] - 1 < leftPads[i] && outIndex[i] > 0) // left
                    {
                        // 计算该点该维度左pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i]) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] - 1 <= rightPads[i] &&
                        outShapes[i] - outIndex[i] - 1 > 0) // right
                    {
                        // 计算该点该维度右pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 2) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i] + 1) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 2
                        inIdxCnt[i].cnt++;
                    }
                }
            } else { // symmetric
                for (uint8_t i = 0; i < DIM; i++) {
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i]; // in
                    if (outIndex[i] < leftPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i] + 1) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] <= rightPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 1) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i]) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 1
                        inIdxCnt[i].cnt++;
                    }
                }
            }
            CastType total0 = 0; // 梯度累加溢出情况是合理的
            CastType compensation0 = 0;
            CastType total = 0; // 梯度累加溢出情况是合理的
            CastType compensation = 0;
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    for(uint8_t a2 = 0; a2 < inIdxCnt[2].cnt / 2; a2++) {
                        uint64_t a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                        // total += inputGM[a2Offset];
                        // ========== Kahan求和核心（替换原来的 total += inputGM[a4Offset]） ==========
                        CastType val = 0;
                        if (std::is_same_v<T, bfloat16_t>) {
                            val = __bfloat162float(inputGM[a2Offset]);
                        } else if (std::is_same_v<T, float16_t>) {
                            val = __half2float(inputGM[a2Offset]);
                        } else {
                            val = inputGM[a2Offset];
                        }
                         // 取出要累加的当前值（你的原始累加值）
                        // 步骤1：先把上一次丢失的误差补回来，再和当前值相加
                        CastType y = val - compensation0; 
                        // 步骤2：普通累加（这就是你原来的 total += val，只是拆出来了）
                        CastType t = total0 + y; 
                        // 步骤3：计算这次累加又丢失了多少误差，存到compensation里
                        compensation0 = (t - total0) - y; 
                        // 步骤4：更新最终的累加和
                        total0 = t;
                        // ======================================
                    }
                    for(uint8_t a2 = inIdxCnt[2].cnt / 2; a2 < inIdxCnt[2].cnt; a2++) {
                        uint64_t a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                        // total += inputGM[a2Offset];
                        // ========== Kahan求和核心（替换原来的 total += inputGM[a4Offset]） ==========
                        CastType val = 0;
                        if (std::is_same_v<T, bfloat16_t>) {
                            val = __bfloat162float(inputGM[a2Offset]);
                        } else if (std::is_same_v<T, float16_t>) {
                            val = __half2float(inputGM[a2Offset]);
                        } else {
                            val = inputGM[a2Offset];
                        }
                         // 取出要累加的当前值（你的原始累加值）
                        // 步骤1：先把上一次丢失的误差补回来，再和当前值相加
                        CastType y = val - compensation; 
                        // 步骤2：普通累加（这就是你原来的 total += val，只是拆出来了）
                        CastType t = total + y; 
                        // 步骤3：计算这次累加又丢失了多少误差，存到compensation里
                        compensation = (t - total) - y; 
                        // 步骤4：更新最终的累加和
                        total = t;
                        // ======================================
                    }
                }
            }
            if (std::is_same_v<T, bfloat16_t>) {
                outputGM[idx] = __float2bfloat16(total0) + __float2bfloat16(total);
            } else if (std::is_same_v<T, float16_t>) {
                outputGM[idx] = __float2half(total0) + __float2half(total);
            } else {
                outputGM[idx] = total0 + total;
            }
        }
    }
} // need: leftPad, inShape, inStride, outputSize(outStride, outShape)

template <typename T, int32_t DIM, bool IS_REFLECT>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t m1, uint32_t m2,uint32_t s0, uint32_t s1, uint32_t s2, 
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides,
    __ubuf__ int64_t* outStrides, __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    using CastType = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t yIdx = idx; // 保留 idx, yIdx 参与计算
        int32_t inIndex[DIM]{0};
        int32_t outIndex[DIM]{0};

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0); // 计算输出索引
        yIdx -= outIndex[0] * outStrides[0];
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * outStrides[1];
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * outStrides[2];
        outIndex[3] = yIdx;

        inIndex[0] = outIndex[0] + leftPads[0]; // 当前输出位置在输入的索引
        inIndex[1] = outIndex[1] + leftPads[1];
        inIndex[2] = outIndex[2] + leftPads[2];
        inIndex[3] = outIndex[3] + leftPads[3];


        if (inIndex[0] < 0 || inIndex[0] >= inShapes[0] || // 判断该点是否被裁剪
            inIndex[1] < 0 || inIndex[1] >= inShapes[1] ||
            inIndex[2] < 0 || inIndex[2] >= inShapes[2] ||
            inIndex[3] < 0 || inIndex[3] >= inShapes[3]) {
            outputGM[idx] = 0;
        } else {
            IdxAndTimes inIdxCnt[DIM];
            if constexpr (IS_REFLECT) {
                for (uint8_t i = 0; i < DIM; i++) {
                    // 在每一维上填充的个数（包括自身in）和偏移
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];  // in
                    if (outIndex[i] - 1 < leftPads[i] && outIndex[i] > 0) // left
                    {
                        // 计算该点该维度左pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i]) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] - 1 <= rightPads[i] &&
                        outShapes[i] - outIndex[i] - 1 > 0) // right
                    {
                        // 计算该点该维度右pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 2) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i] + 1) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 2
                        inIdxCnt[i].cnt++;
                    }
                }
            } else { // symmetric
                for (uint8_t i = 0; i < DIM; i++) {
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i]; // in
                    if (outIndex[i] < leftPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i] + 1) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] <= rightPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 1) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i]) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 1
                        inIdxCnt[i].cnt++;
                    }
                }
            }
            CastType total = 0; // 梯度累加溢出情况是合理的
            CastType compensation = 0;
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    for(uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                        uint64_t a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                        for(uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                            uint64_t a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                            // total += inputGM[a3Offset];
                            // ========== Kahan求和核心（替换原来的 total += inputGM[a4Offset]） ==========
                            CastType val = 0;
                            if (std::is_same_v<T, bfloat16_t>) {
                                val = __bfloat162float(inputGM[a3Offset]);
                            } else if (std::is_same_v<T, float16_t>) {
                                val = __half2float(inputGM[a3Offset]);
                            } else {
                                val = inputGM[a3Offset];
                            }
                            // 取出要累加的当前值（你的原始累加值）
                            // 步骤1：先把上一次丢失的误差补回来，再和当前值相加
                            CastType y = val - compensation; 
                            // 步骤2：普通累加（这就是你原来的 total += val，只是拆出来了）
                            CastType t = total + y; 
                            // 步骤3：计算这次累加又丢失了多少误差，存到compensation里
                            compensation = (t - total) - y; 
                            // 步骤4：更新最终的累加和
                            total = t;
                        }
                    }
                }
            }
            if (std::is_same_v<T, bfloat16_t>) {
                outputGM[idx] = __float2bfloat16(total);
            } else if (std::is_same_v<T, float16_t>) {
                outputGM[idx] = __float2half(total);
            } else {
                outputGM[idx] = total;
            }
        }
    }
} // need: leftPad, inShape, inStride, outputSize(outStride, outShape)

template <typename T, int32_t DIM, bool IS_REFLECT>
__simt_vf__ LAUNCH_BOUND(MIRROR_EIGHTH_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, 
    __ubuf__ int64_t* inShapes, __ubuf__ int64_t* outShapes, __ubuf__ int64_t* inStrides,
    __ubuf__ int64_t* outStrides, __ubuf__ int64_t* leftPads, __ubuf__ int64_t* rightPads)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    using CastType = std::conditional_t<
        std::is_same_v<T, bfloat16_t>, float32_t, std::conditional_t<std::is_same_v<T, float16_t>, float32_t, T>>;

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t yIdx = idx; // 保留 idx, yIdx 参与计算
        int32_t inIndex[DIM]{0};
        int32_t outIndex[DIM]{0};

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * static_cast<int32_t>(outStrides[0]);
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * static_cast<int32_t>(outStrides[1]);
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * static_cast<int32_t>(outStrides[2]);
        outIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= outIndex[3] * static_cast<int32_t>(outStrides[3]);
        outIndex[4] = yIdx;

        // outIndex[0] = yIdx / outStrides[0];
        // yIdx -= outIndex[0] * outStrides[0];
        // outIndex[1] = yIdx / outStrides[1];
        // yIdx -= outIndex[1] * outStrides[1];
        // outIndex[2] = yIdx / outStrides[2];
        // yIdx -= outIndex[2] * outStrides[2];
        // outIndex[3] = yIdx / outStrides[3];
        // yIdx -= outIndex[3] * outStrides[3];
        // outIndex[4] = yIdx;

        inIndex[0] = outIndex[0] + static_cast<int32_t>(leftPads[0]); // 当前输出位置在输入的索引
        inIndex[1] = outIndex[1] + static_cast<int32_t>(leftPads[1]);
        inIndex[2] = outIndex[2] + static_cast<int32_t>(leftPads[2]);
        inIndex[3] = outIndex[3] + static_cast<int32_t>(leftPads[3]);
        inIndex[4] = outIndex[4] + static_cast<int32_t>(leftPads[4]);


        if (inIndex[0] < 0 || inIndex[0] >= static_cast<int32_t>(inShapes[0]) || // 判断该点是否被裁剪
            inIndex[1] < 0 || inIndex[1] >= static_cast<int32_t>(inShapes[1]) ||
            inIndex[2] < 0 || inIndex[2] >= static_cast<int32_t>(inShapes[2]) ||
            inIndex[3] < 0 || inIndex[3] >= static_cast<int32_t>(inShapes[3]) ||
            inIndex[4] < 0 || inIndex[4] >= static_cast<int32_t>(inShapes[4])) {
            outputGM[idx] = 0;
        } else {
            IdxAndTimes inIdxCnt[DIM];
            if constexpr (IS_REFLECT) {
                for (uint8_t i = 0; i < DIM; i++) {
                    // 在每一维上填充的个数（包括自身in）和偏移
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i];  // in
                    if (outIndex[i] - 1 < leftPads[i] && outIndex[i] > 0) // left
                    {
                        // 计算该点该维度左pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i]) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] - 1 <= rightPads[i] &&
                        outShapes[i] - outIndex[i] - 1 > 0) // right
                    {
                        // 计算该点该维度右pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 2) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i] + 1) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 2
                        inIdxCnt[i].cnt++;
                    }
                }
            } else { // symmetric
                for (uint8_t i = 0; i < DIM; i++) {
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * inStrides[i]; // in
                    if (outIndex[i] < leftPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - leftPads[i] + 1) * inStrides[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (outShapes[i] - outIndex[i] <= rightPads[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * outShapes[i] - outIndex[i] + leftPads[i] - 1) * inStrides[i];
                            // (Simt::Abs(outIndex[i] - outShapes[i]) + outShapes[i] + leftPads[i] - 1) * inStrides[i] = 2 * outputSize - idx + left0 - 1
                        inIdxCnt[i].cnt++;
                    }
                }
            }
            CastType total0 = 0; // 梯度累加溢出情况是合理的
            CastType compensation0 = 0;
            CastType total = 0; // 梯度累加溢出情况是合理的
            CastType compensation = 0;
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    for(uint8_t a2 = 0; a2 < inIdxCnt[2].cnt; a2++) {
                        uint64_t a2Offset = a1Offset + inIdxCnt[2].inGmIdx[a2];
                        for(uint8_t a3 = 0; a3 < inIdxCnt[3].cnt; a3++) {
                            uint64_t a3Offset = a2Offset + inIdxCnt[3].inGmIdx[a3];
                            for(uint8_t a4 = 0; a4 < inIdxCnt[4].cnt / 2; a4++){
                                uint64_t a4Offset = a3Offset + inIdxCnt[4].inGmIdx[a4];
                                // total += inputGM[a4Offset];
                                // ========== Kahan求和核心（替换原来的 total += inputGM[a4Offset]） ==========
                                CastType val = 0;
                                if (std::is_same_v<T, bfloat16_t>) {
                                    val = __bfloat162float(inputGM[a4Offset]);
                                } else if (std::is_same_v<T, float16_t>) {
                                    val = __half2float(inputGM[a4Offset]);
                                } else {
                                    val = inputGM[a4Offset];
                                }
                                 // 取出要累加的当前值（你的原始累加值）
                                // 步骤1：先把上一次丢失的误差补回来，再和当前值相加
                                CastType y = val - compensation0; 
                                // 步骤2：普通累加（这就是你原来的 total += val，只是拆出来了）
                                CastType t = total0 + y; 
                                // 步骤3：计算这次累加又丢失了多少误差，存到compensation里
                                compensation0 = (t - total0) - y; 
                                // 步骤4：更新最终的累加和
                                total0 = t;
                                // ======================================
                            }
                            for(uint8_t a4 = inIdxCnt[4].cnt / 2; a4 < inIdxCnt[4].cnt; a4++){
                                uint64_t a4Offset = a3Offset + inIdxCnt[4].inGmIdx[a4];
                                // total += inputGM[a4Offset];
                                // ========== Kahan求和核心（替换原来的 total += inputGM[a4Offset]） ==========
                                CastType val = 0;
                                if (std::is_same_v<T, bfloat16_t>) {
                                    val = __bfloat162float(inputGM[a4Offset]);
                                } else if (std::is_same_v<T, float16_t>) {
                                    val = __half2float(inputGM[a4Offset]);
                                } else {
                                    val = inputGM[a4Offset];
                                }
                                 // 取出要累加的当前值（你的原始累加值）
                                // 步骤1：先把上一次丢失的误差补回来，再和当前值相加
                                CastType y = val - compensation; 
                                // 步骤2：普通累加（这就是你原来的 total += val，只是拆出来了）
                                CastType t = total + y; 
                                // 步骤3：计算这次累加又丢失了多少误差，存到compensation里
                                compensation = (t - total) - y; 
                                // 步骤4：更新最终的累加和
                                total = t;
                                // ======================================
                            }
                        }
                    }
                }
            }
            if (std::is_same_v<T, bfloat16_t>) {
                outputGM[idx] = __float2bfloat16(total0) + __float2bfloat16(total);
            } else if (std::is_same_v<T, float16_t>) {
                outputGM[idx] = __float2half(total0) + __float2half(total);
            } else {
                outputGM[idx] = total0 + total;
            }
        }
    }
} // need: leftPad, inShape, inStride, outputSize(outStride, outShape)

template <typename T, int32_t KEY>
__aicore__ inline void PadGradMirrorSimt<T, KEY>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum();
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD_->dimNum;
    // AscendC::printf("------------------dim=%d", mDimNum);

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeGradMirrorDimOne<T, IS_REFLECT>>(
            Simt::Dim3(MIRROR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), mTD_->outShape[0], mBlockIdx_, blockNum, mTD_->inShape[0],
            mTD_->leftPad[0], mTD_->rightPad[0]);
        return;
    }

    uint32_t outputSize = mTD_->outShape[0] * mTD_->outStride[0];

    uint32_t s[8];
    uint32_t m[8];
    for (uint32_t i = 0; i < mDimNum - 1; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD_->outStride[i]));
    }

    __ubuf__ int64_t inShapes[8];
    __ubuf__ int64_t outShapes[8];
    __ubuf__ int64_t inStrides[8];
    __ubuf__ int64_t outStrides[8];
    __ubuf__ int64_t leftPads[8];
    __ubuf__ int64_t rightPads[8];

    for (int i = 0; i < mDimNum; i++){
        inShapes[i] = static_cast<int64_t>(mTD_->inShape[i]);
        outShapes[i] = static_cast<int64_t>(mTD_->outShape[i]);
        inStrides[i] = static_cast<int64_t>(mTD_->inStride[i]);
        outStrides[i] = static_cast<int64_t>(mTD_->outStride[i]);
        leftPads[i] = mTD_->leftPad[i];
        rightPads[i] = mTD_->rightPad[i];
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeGradMirrorDimTwo<T, 2, IS_REFLECT>>(
            Simt::Dim3(MIRROR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, m[0], s[0], 
            inShapes, outShapes, inStrides, outStrides, leftPads, rightPads);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeGradMirrorDimThree<T, 3, IS_REFLECT>>(
            Simt::Dim3(MIRROR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, m[0], m[1], s[0], s[1], 
            inShapes, outShapes, inStrides, outStrides, leftPads, rightPads);
    } else if (mDimNum == 4) {
        Simt::VF_CALL<SimtComputeGradMirrorDimFour<T, 4, IS_REFLECT>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], s[0], s[1], s[2], 
            inShapes, outShapes, inStrides, outStrides, leftPads, rightPads);
    } 
    else if (mDimNum == 5) {
        Simt::VF_CALL<SimtComputeGradMirrorDimFive<T, 5, IS_REFLECT>>(
            Simt::Dim3(MIRROR_EIGHTH_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, m[0], m[1],
            m[2], m[3], s[0], s[1], s[2], s[3], inShapes, outShapes, inStrides, outStrides, leftPads, rightPads);
    } 
    // else if (mDimNum == 6) {
    //     Simt::VF_CALL<SimtComputeCircularDimSix<T, 6>>(
    //         Simt::Dim3(CIRCULAR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], m[4], s[0], s[1], s[2], s[3], s[4]);
    // } else if (mDimNum == 7) {
    //     Simt::VF_CALL<SimtComputeCircularDimSeven<T, 7>>(
    //         Simt::Dim3(CIRCULAR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], m[4], m[5], s[0], s[1], s[2], s[3], s[4], s[5]);
    // } else if (mDimNum == 8) {
    //     Simt::VF_CALL<SimtComputeCircularDimEight<T, 8>>(
    //         Simt::Dim3(CIRCULAR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], m[4], m[5], m[6], s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    // }
}
} // namespace PadV3Grad
#endif