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

template <typename T, bool IS_REFLECT>
__simt_vf__ LAUNCH_BOUND(MIRROR_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum, uint32_t inShape0,
    int32_t left0, int32_t right0)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };

    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t inIndex0 = idx + left0;

        if constexpr (IS_REFLECT) {
            if (inIndex0 < 0 || inIndex0 >= inShape0) // 判断该点是否被裁剪
            {
                outputGM[idx] = 0;
            } else {
                IdxAndTimes inIdxCnt;
                inIdxCnt.inGmIdx[0] = inIndex0; // in
                if (idx - 1 < left0 && idx > 0) // left 该点该维度被左pad需要
                {
                    // 计算该点该维度左pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = Simt::Abs(int32_t(idx) - int32_t(left0));  // 支持的数据类型为int32_t、int64_t、half、float。
                    inIdxCnt.cnt++;
                }
                if (outputSize - idx - 1 <= right0 && outputSize - idx - 1 > 0) // right 该点该维度被右pad需要
                {
                    // 计算该点该维度右pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = 2 * outputSize - idx + left0 - 2;  //Simt::Abs(idx - outputSize + 1) + outputSize + left0 - 1 = 2 * outputSize - idx + left0 - 2
                    inIdxCnt.cnt++;
                }
                T total = 0; // 梯度累加溢出情况是合理的
                for (uint8_t a0 = 0; a0 < inIdxCnt.cnt; a0++) {
                    uint32_t a0Offset = inIdxCnt.inGmIdx[a0];
                    total += inputGM[a0Offset];
                }
                outputGM[idx] = total;
            }
        } else {                                      // symmetric
            if (inIndex0 < 0 || inIndex0 >= inShape0) // 判断该点是否被裁剪
            {
                outputGM[idx] = 0;
            } else {
                IdxAndTimes inIdxCnt;
                inIdxCnt.inGmIdx[0] = inIndex0; // in
                if (idx < left0)                // left
                {
                    // 计算该点该维度左pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = Simt::Abs(idx - left0 + 1);
                    inIdxCnt.cnt++;
                }
                if (outputSize - idx <= right0) // right
                {
                    // 计算该点该维度右pad在输入GM上的偏移
                    inIdxCnt.inGmIdx[inIdxCnt.cnt] = 2 * outputSize - idx + left0 - 1;  // Simt::Abs(idx - outputSize) + outputSize + left0 - 1 = 2 * outputSize - idx + left0 - 1
                    inIdxCnt.cnt++;
                }
                T total = 0; // 梯度累加溢出情况是合理的
                for (uint8_t a0 = 0; a0 < inIdxCnt.cnt; a0++) {
                    uint32_t a0Offset = inIdxCnt.inGmIdx[a0];
                    total += inputGM[a0Offset];
                }
                outputGM[idx] = total;
            }
        }
    }
} // need: leftPad, inShape, inStride, outputSize(outStride, outShape)

// reflect/symmetric
template <typename T, int32_t DIM, bool IS_REFLECT>
__simt_vf__ LAUNCH_BOUND(MIRROR_THREAD_DIM) __aicore__ void SimtComputeGradMirrorDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t s0)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[CONST3]{0};
        uint8_t cnt = 1;
    };
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t yIdx = idx; // 保留 idx, yIdx 参与计算
        int32_t inIndex[DIM]{0};
        int32_t outIndex[DIM]{0};

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0); // 计算输出索引
        outIndex[1] = yIdx - outIndex[0] * tD->outStride[0];

        inIndex[0] = outIndex[0] + tD->leftPad[0]; // 当前输出位置在输入的索引
        inIndex[1] = outIndex[1] + tD->leftPad[1];

        if (inIndex[0] < 0 || inIndex[0] >= tD->inShape[0] || // 判断该点是否被裁剪
            inIndex[1] < 0 || inIndex[1] >= tD->inShape[1]) {
            outputGM[idx] = 0;
        } else {
            IdxAndTimes inIdxCnt[DIM];
            if constexpr (IS_REFLECT) {
                for (uint8_t i = 0; i < DIM; i++) {
                    // 在每一维上填充的个数（包括自身in）和偏移
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * tD->inStride[i];  // in
                    if (outIndex[i] - 1 < tD->leftPad[i] && outIndex[i] > 0) // left
                    {
                        // 计算该点该维度左pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - tD->leftPad[i]) * tD->inStride[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (tD->outShape[i] - outIndex[i] - 1 <= tD->rightPad[i] &&
                        tD->outShape[i] - outIndex[i] - 1 > 0) // right
                    {
                        // 计算该点该维度右pad在输入GM上的偏移
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * tD->outShape[i] - outIndex[i] + tD->leftPad[i] - 2) * tD->inStride[i];
                            // (Simt::Abs(outIndex[i] - tD->outShape[i] + 1) + tD->outShape[i] + tD->leftPad[i] - 1) * tD->inStride[i] = 2 * outputSize - idx + left0 - 2
                        inIdxCnt[i].cnt++;
                    }
                }
            } else { // symmetric
                for (uint8_t i = 0; i < DIM; i++) {
                    inIdxCnt[i].inGmIdx[0] = inIndex[i] * tD->inStride[i]; // in
                    if (outIndex[i] < tD->leftPad[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] =
                            Simt::Abs(outIndex[i] - tD->leftPad[i] + 1) * tD->inStride[i];
                        inIdxCnt[i].cnt++;
                    }
                    if (tD->outShape[i] - outIndex[i] <= tD->rightPad[i]) {
                        inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt] = (2 * tD->outShape[i] - outIndex[i] + tD->leftPad[i] - 1) * tD->inStride[i];
                            // (Simt::Abs(outIndex[i] - tD->outShape[i]) + tD->outShape[i] + tD->leftPad[i] - 1) * tD->inStride[i] = 2 * outputSize - idx + left0 - 1
                        inIdxCnt[i].cnt++;
                    }
                }
            }
            T total = 0; // 梯度累加溢出情况是合理的
            for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt; a0++) {
                uint64_t a0Offset = inIdxCnt[0].inGmIdx[a0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt; a1++) {
                    uint64_t a1Offset = a0Offset + inIdxCnt[1].inGmIdx[a1];
                    total += inputGM[a1Offset];
                }
            }
            outputGM[idx] = total;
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
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD_->outStride[0]));
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeGradMirrorDimTwo<T, 2, IS_REFLECT>>(
            Simt::Dim3(MIRROR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], s[0]);
    }
    // else if (mDimNum == 3) {
    // } else if (mDimNum == 4) {
    //     Simt::VF_CALL<SimtComputeCircularDimFour<T, 4>>(
    //         Simt::Dim3(CIRCULAR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], s[0], s[1], s[2]);
    // } else if (mDimNum == 5) {
    //     Simt::VF_CALL<SimtComputeCircularDimFive<T, 5>>(
    //         Simt::Dim3(CIRCULAR_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], s[0], s[1], s[2], s[3]);
    // } else if (mDimNum == 6) {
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