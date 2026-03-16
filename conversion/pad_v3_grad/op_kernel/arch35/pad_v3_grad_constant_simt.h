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
 * \file pad_grad_constant_simt.h
 * \brief pad_grad_constant_simt
 */

#ifndef PAD_GRAD_CONSTANT_SIMT_H
#define PAD_GRAD_CONSTANT_SIMT_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "pad_v3_grad_struct.h"

#ifdef __DAV_FPGA__
constexpr int32_t THREAD_DIM = 512;
#else
constexpr int32_t THREAD_DIM = 2048;
#endif

namespace PadV3Grad {
using namespace AscendC;

template <typename T>
class PadV3GradConstantSimt {
public:
    __aicore__ inline PadV3GradConstantSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM_;
    GlobalTensor<T> mOutputGM_;

    uint32_t mBlockIdx_;
    const PadV3GradACTilingData* mTD_;
};

template <typename T>
__aicore__ inline void PadV3GradConstantSimt<T>::Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;
    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t inShape0, int32_t left0)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t yIdx = idx;

        int32_t inIndex0 = yIdx + left0;
        if (inIndex0 < 0 || inIndex0 >= inShape0) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM[inIndex0];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t outStride0, uint32_t inStride0, uint32_t inShape0, uint32_t inShape1, uint32_t m0, uint32_t s0,
    int32_t left0, int32_t left1)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex[DIM]{0};
        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * outStride0;
        inIndex[1] = yIdx;

        inIndex[0] = inIndex[0] + left0;
        inIndex[1] = inIndex[1] + left1;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset = uint32_t(inIndex[0]) * inStride0 + uint32_t(inIndex[1]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t outStride0, uint32_t outStride1, uint32_t inStride0, uint32_t inStride1, uint32_t inShape0,
    uint32_t inShape1, uint32_t inShape2, uint32_t m0, uint32_t m1, uint32_t s0, uint32_t s1, int32_t left0,
    int32_t left1, int32_t left2)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * outStride0;
        inIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= inIndex[1] * outStride1;
        inIndex[2] = yIdx;

        inIndex[0] = inIndex[0] + left0;
        inIndex[1] = inIndex[1] + left1;
        inIndex[2] = inIndex[2] + left2;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset =
                uint32_t(inIndex[0]) * inStride0 + uint32_t(inIndex[1]) * inStride1 + uint32_t(inIndex[2]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t outStride0, uint32_t outStride1, uint32_t outStride2, uint32_t inStride0, uint32_t inStride1,
    uint32_t inStride2, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t inShape3, uint32_t m0,
    uint32_t m1, uint32_t m2, uint32_t s0, uint32_t s1, uint32_t s2, int32_t left0, int32_t left1, int32_t left2,
    int32_t left3)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * outStride0;
        inIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= inIndex[1] * outStride1;
        inIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= inIndex[2] * outStride2;
        inIndex[3] = yIdx;

        inIndex[0] = inIndex[0] + left0;
        inIndex[1] = inIndex[1] + left1;
        inIndex[2] = inIndex[2] + left2;
        inIndex[3] = inIndex[3] + left3;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset = uint32_t(inIndex[0]) * inStride0 + uint32_t(inIndex[1]) * inStride1 +
                                   uint32_t(inIndex[2]) * inStride2 + uint32_t(inIndex[3]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t inShape3, uint32_t inShape4,
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= inIndex[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= inIndex[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= inIndex[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndex[4] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = inIndex[i] + static_cast<int32_t>(tD->leftPad[i]);
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset = static_cast<uint32_t>(inIndex[0]) * static_cast<uint32_t>(tD->inStride[0]) +
                                   static_cast<uint32_t>(inIndex[1]) * static_cast<uint32_t>(tD->inStride[1]) +
                                   static_cast<uint32_t>(inIndex[2]) * static_cast<uint32_t>(tD->inStride[2]) +
                                   static_cast<uint32_t>(inIndex[3]) * static_cast<uint32_t>(tD->inStride[3]) +
                                   static_cast<uint32_t>(inIndex[4]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimSix(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t inShape3, uint32_t inShape4,
    uint32_t inShape5, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, uint32_t s0, uint32_t s1,
    uint32_t s2, uint32_t s3, uint32_t s4)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        // int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * static_cast<int32_t>(tD->outStride[0]); //outstride uint转为int类型 数据很大时是否会丢失
        inIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= inIndex[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= inIndex[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= inIndex[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndex[4] = Simt::UintDiv(yIdx, m4, s4);
        yIdx -= inIndex[4] * static_cast<int32_t>(tD->outStride[4]);
        inIndex[5] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = inIndex[i] + static_cast<int32_t>(tD->leftPad[i]);  //两个int相加是否会溢出
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4 || inIndex[5] < 0 || inIndex[5] >= inShape5) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset = static_cast<uint32_t>(inIndex[0]) * static_cast<uint32_t>(tD->inStride[0]) +
                                   static_cast<uint32_t>(inIndex[1]) * static_cast<uint32_t>(tD->inStride[1]) +
                                   static_cast<uint32_t>(inIndex[2]) * static_cast<uint32_t>(tD->inStride[2]) +
                                   static_cast<uint32_t>(inIndex[3]) * static_cast<uint32_t>(tD->inStride[3]) +
                                   static_cast<uint32_t>(inIndex[4]) * static_cast<uint32_t>(tD->inStride[4]) +
                                   static_cast<uint32_t>(inIndex[5]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimSeven(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t inShape3, uint32_t inShape4,
    uint32_t inShape5, uint32_t inShape6, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, uint32_t m5,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4, uint32_t s5)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        // int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= inIndex[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= inIndex[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= inIndex[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndex[4] = Simt::UintDiv(yIdx, m4, s4);
        yIdx -= inIndex[4] * static_cast<int32_t>(tD->outStride[4]);
        inIndex[5] = Simt::UintDiv(yIdx, m5, s5);
        yIdx -= inIndex[5] * static_cast<int32_t>(tD->outStride[5]);
        inIndex[6] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = inIndex[i] + static_cast<int32_t>(tD->leftPad[i]);
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4 || inIndex[5] < 0 || inIndex[5] >= inShape5 || inIndex[6] < 0 ||
            inIndex[6] >= inShape5) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset = static_cast<uint32_t>(inIndex[0]) * static_cast<uint32_t>(tD->inStride[0]) +
                                   static_cast<uint32_t>(inIndex[1]) * static_cast<uint32_t>(tD->inStride[1]) +
                                   static_cast<uint32_t>(inIndex[2]) * static_cast<uint32_t>(tD->inStride[2]) +
                                   static_cast<uint32_t>(inIndex[3]) * static_cast<uint32_t>(tD->inStride[3]) +
                                   static_cast<uint32_t>(inIndex[4]) * static_cast<uint32_t>(tD->inStride[4]) +
                                   static_cast<uint32_t>(inIndex[5]) * static_cast<uint32_t>(tD->inStride[5]) +
                                   static_cast<uint32_t>(inIndex[6]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimEight(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t inShape3, uint32_t inShape4,
    uint32_t inShape5, uint32_t inShape6, uint32_t inShape7, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3,
    uint32_t m4, uint32_t m5, uint32_t m6, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4, uint32_t s5,
    uint32_t s6)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        // int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        inIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= inIndex[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= inIndex[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= inIndex[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= inIndex[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndex[4] = Simt::UintDiv(yIdx, m4, s4);
        yIdx -= inIndex[4] * static_cast<int32_t>(tD->outStride[4]);
        inIndex[5] = Simt::UintDiv(yIdx, m5, s5);
        yIdx -= inIndex[5] * static_cast<int32_t>(tD->outStride[5]);
        inIndex[6] = Simt::UintDiv(yIdx, m6, s6);
        yIdx -= inIndex[6] * static_cast<int32_t>(tD->outStride[6]);
        inIndex[7] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = inIndex[i] + static_cast<int32_t>(tD->leftPad[i]);
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4 || inIndex[5] < 0 || inIndex[5] >= inShape5 || inIndex[6] < 0 ||
            inIndex[6] >= inShape6 || inIndex[7] < 0 || inIndex[7] >= inShape7) {
            outputGM[idx] = 0;
        } else {
            uint32_t inputOffset = static_cast<uint32_t>(inIndex[0]) * static_cast<uint32_t>(tD->inStride[0]) +
                                   static_cast<uint32_t>(inIndex[1]) * static_cast<uint32_t>(tD->inStride[1]) +
                                   static_cast<uint32_t>(inIndex[2]) * static_cast<uint32_t>(tD->inStride[2]) +
                                   static_cast<uint32_t>(inIndex[3]) * static_cast<uint32_t>(tD->inStride[3]) +
                                   static_cast<uint32_t>(inIndex[4]) * static_cast<uint32_t>(tD->inStride[4]) +
                                   static_cast<uint32_t>(inIndex[5]) * static_cast<uint32_t>(tD->inStride[5]) +
                                   static_cast<uint32_t>(inIndex[6]) * static_cast<uint32_t>(tD->inStride[6]) +
                                   static_cast<uint32_t>(inIndex[7]);
            outputGM[idx] = inputGM[inputOffset];
        }
    }
}

template <typename T>
__aicore__ inline void PadV3GradConstantSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD_->dimNum; // 维度数

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeDimOne<T>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            mTD_->outShape[0], mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->leftPad[0]);
        return;
    }

    uint32_t outputSize = mTD_->outShape[0] * mTD_->outStride[0];
    if (outputSize == 0) {
        return;
    }

    uint32_t s[8];
    uint32_t m[8];

    for (uint32_t i = 0; i < mDimNum; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD_->outStride[i]));
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeDimTwo<T, 2>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            outputSize, mBlockIdx_, blockNum, mTD_->outStride[0], mTD_->inStride[0], mTD_->inShape[0], mTD_->inShape[1],
            m[0], s[0], mTD_->leftPad[0], mTD_->leftPad[1]);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeDimThree<T, 3>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            outputSize, mBlockIdx_, blockNum, mTD_->outStride[0], mTD_->outStride[1], mTD_->inStride[0],
            mTD_->inStride[1], mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2], m[0], m[1], s[0], s[1],
            mTD_->leftPad[0], mTD_->leftPad[1], mTD_->leftPad[2]);
    } else if (mDimNum == 4) {
        Simt::VF_CALL<SimtComputeDimFour<T, 4>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            outputSize, mBlockIdx_, blockNum, mTD_->outStride[0], mTD_->outStride[1], mTD_->outStride[2],
            mTD_->inStride[0], mTD_->inStride[1], mTD_->inStride[2], mTD_->inShape[0], mTD_->inShape[1],
            mTD_->inShape[2], mTD_->inShape[3], m[0], m[1], m[2], s[0], s[1], s[2], mTD_->leftPad[0], mTD_->leftPad[1],
            mTD_->leftPad[2], mTD_->leftPad[3]);
    } else if (mDimNum == 5) {
        Simt::VF_CALL<SimtComputeDimFive<T, 5>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2],
            mTD_->inShape[3], mTD_->inShape[4], m[0], m[1], m[2], m[3], s[0], s[1], s[2], s[3]);
    } else if (mDimNum == 6) {
        Simt::VF_CALL<SimtComputeDimSix<T, 6>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2],
            mTD_->inShape[3], mTD_->inShape[4], mTD_->inShape[5], m[0], m[1], m[2], m[3], m[4], s[0], s[1], s[2], s[3],
            s[4]);
    } else if (mDimNum == 7) {
        Simt::VF_CALL<SimtComputeDimSeven<T, 7>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2],
            mTD_->inShape[3], mTD_->inShape[4], mTD_->inShape[5], mTD_->inShape[6], m[0], m[1], m[2], m[3], m[4], m[5],
            s[0], s[1], s[2], s[3], s[4], s[5]);
    } else if (mDimNum == 8) {
        Simt::VF_CALL<SimtComputeDimEight<T, 8>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2],
            mTD_->inShape[3], mTD_->inShape[4], mTD_->inShape[5], mTD_->inShape[6], mTD_->inShape[7], m[0], m[1], m[2],
            m[3], m[4], m[5], m[6], s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    }
}
} // namespace PadV3Grad

#endif