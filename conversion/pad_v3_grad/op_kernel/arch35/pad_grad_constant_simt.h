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
 * \file pad_simt.h
 * \brief pad_simt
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
class PadGradSimt {
public:
    __aicore__ inline PadGradSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM;  // GM gradOutput
    GlobalTensor<T> mOutputGM; // GM padV3GradOut

    uint32_t mBlockIdx;               // 核号
    const PadV3GradACTilingData* mTD; // tilingData
};

template <typename T>
__aicore__ inline void PadGradSimt<T>::Init(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadV3GradACTilingData* tilingData)
{
    mBlockIdx = GetBlockIdx();
    mTD = tilingData;
    mInputGM.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM.SetGlobalBuffer((__gm__ T*)y);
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
    uint32_t inStride0, uint32_t inShape0, uint32_t inShape1, uint32_t m0, uint32_t s0, int32_t left0, int32_t left1)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * inStride0;
        outIndex[1] = yIdx;

        inIndex[0] = outIndex[0] + left0;
        inIndex[1] = outIndex[1] + left1;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM[inIndex[0] * inStride0 + inIndex[1]];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t inStride0, uint32_t inStride1, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2, uint32_t m0,
    uint32_t m1, uint32_t s0, uint32_t s1, int32_t left0, int32_t left1, int32_t left2)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * inStride0;
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * inStride1;
        outIndex[2] = yIdx;

        inIndex[0] = outIndex[0] + left0;
        inIndex[1] = outIndex[1] + left1;
        inIndex[2] = outIndex[2] + left2;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM[inIndex[0] * inStride0 + inIndex[1] * inStride1 + inIndex[2]];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t inStride0, uint32_t inStride1, uint32_t inStride2, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2,
    uint32_t inShape3, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t s0, uint32_t s1, uint32_t s2, int32_t left0,
    int32_t left1, int32_t left2, int32_t left3)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * inStride0;
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * inStride1;
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * inStride2;
        outIndex[3] = yIdx;

        inIndex[0] = outIndex[0] + left0;
        inIndex[1] = outIndex[1] + left1;
        inIndex[2] = outIndex[2] + left2;
        inIndex[3] = outIndex[3] + left3;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] =
                inputGM[inIndex[0] * inStride0 + inIndex[1] * inStride1 + inIndex[2] * inStride2 + inIndex[3]];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtComputeDimFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t inStride0, uint32_t inStride1, uint32_t inStride2, uint32_t inStride3, uint32_t inShape0,
    uint32_t inShape1, uint32_t inShape2, uint32_t inShape3, uint32_t inShape4, uint32_t m0, uint32_t m1, uint32_t m2,
    uint32_t m3, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, int32_t left0, int32_t left1, int32_t left2,
    int32_t left3, int32_t left4)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * inStride0;
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * inStride1;
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * inStride2;
        outIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= outIndex[3] * inStride3;
        outIndex[4] = yIdx;

        inIndex[0] = outIndex[0] + left0;
        inIndex[1] = outIndex[1] + left1;
        inIndex[2] = outIndex[2] + left2;
        inIndex[3] = outIndex[3] + left3;
        inIndex[4] = outIndex[4] + left4;

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM
                [inIndex[0] * inStride0 + inIndex[1] * inStride1 + inIndex[2] * inStride2 + inIndex[3] * inStride3 +
                 inIndex[4]];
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
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * static_cast<int32_t>(tD->inStride[0]);
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * static_cast<int32_t>(tD->inStride[1]);
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * static_cast<int32_t>(tD->inStride[2]);
        outIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= outIndex[3] * static_cast<int32_t>(tD->inStride[3]);
        outIndex[4] = Simt::UintDiv(yIdx, m4, s4);
        yIdx -= outIndex[4] * static_cast<int32_t>(tD->inStride[4]);
        outIndex[5] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = outIndex[i] + static_cast<int32_t>(tD->leftPad[i]);
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4 || inIndex[5] < 0 || inIndex[5] >= inShape5) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM
                [inIndex[0] * static_cast<int32_t>(tD->inStride[0]) +
                 inIndex[1] * static_cast<int32_t>(tD->inStride[1]) +
                 inIndex[2] * static_cast<int32_t>(tD->inStride[2]) +
                 inIndex[3] * static_cast<int32_t>(tD->inStride[3]) +
                 inIndex[4] * static_cast<int32_t>(tD->inStride[4]) + inIndex[5]];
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
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * static_cast<int32_t>(tD->inStride[0]);
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * static_cast<int32_t>(tD->inStride[1]);
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * static_cast<int32_t>(tD->inStride[2]);
        outIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= outIndex[3] * static_cast<int32_t>(tD->inStride[3]);
        outIndex[4] = Simt::UintDiv(yIdx, m4, s4);
        yIdx -= outIndex[4] * static_cast<int32_t>(tD->inStride[4]);
        outIndex[5] = Simt::UintDiv(yIdx, m5, s5);
        yIdx -= outIndex[5] * static_cast<int32_t>(tD->inStride[5]);
        outIndex[6] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = outIndex[i] + static_cast<int32_t>(tD->leftPad[i]);
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4 || inIndex[5] < 0 || inIndex[5] >= inShape5 || inIndex[6] < 0 ||
            inIndex[6] >= inShape5) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM
                [inIndex[0] * static_cast<int32_t>(tD->inStride[0]) +
                 inIndex[1] * static_cast<int32_t>(tD->inStride[1]) +
                 inIndex[2] * static_cast<int32_t>(tD->inStride[2]) +
                 inIndex[3] * static_cast<int32_t>(tD->inStride[3]) +
                 inIndex[4] * static_cast<int32_t>(tD->inStride[4]) +
                 inIndex[5] * static_cast<int32_t>(tD->inStride[5]) + inIndex[6]];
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
        int32_t outIndex[DIM]{0};
        int32_t inIndex[DIM]{0};

        uint32_t yIdx = idx;

        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        yIdx -= outIndex[0] * static_cast<int32_t>(tD->inStride[0]);
        outIndex[1] = Simt::UintDiv(yIdx, m1, s1);
        yIdx -= outIndex[1] * static_cast<int32_t>(tD->inStride[1]);
        outIndex[2] = Simt::UintDiv(yIdx, m2, s2);
        yIdx -= outIndex[2] * static_cast<int32_t>(tD->inStride[2]);
        outIndex[3] = Simt::UintDiv(yIdx, m3, s3);
        yIdx -= outIndex[3] * static_cast<int32_t>(tD->inStride[3]);
        outIndex[4] = Simt::UintDiv(yIdx, m4, s4);
        yIdx -= outIndex[4] * static_cast<int32_t>(tD->inStride[4]);
        outIndex[5] = Simt::UintDiv(yIdx, m5, s5);
        yIdx -= outIndex[5] * static_cast<int32_t>(tD->inStride[5]);
        outIndex[6] = Simt::UintDiv(yIdx, m6, s6);
        yIdx -= outIndex[6] * static_cast<int32_t>(tD->inStride[6]);
        outIndex[7] = yIdx;

        for (int32_t i = 0; i < DIM; i++) {
            inIndex[i] = outIndex[i] + static_cast<int32_t>(tD->leftPad[i]);
        }

        if (inIndex[0] < 0 || inIndex[0] >= inShape0 || inIndex[1] < 0 || inIndex[1] >= inShape1 || inIndex[2] < 0 ||
            inIndex[2] >= inShape2 || inIndex[3] < 0 || inIndex[3] >= inShape3 || inIndex[4] < 0 ||
            inIndex[4] >= inShape4 || inIndex[5] < 0 || inIndex[5] >= inShape5 || inIndex[6] < 0 ||
            inIndex[6] >= inShape6 || inIndex[7] < 0 || inIndex[7] >= inShape7) {
            outputGM[idx] = 0;
        } else {
            outputGM[idx] = inputGM
                [inIndex[0] * static_cast<int32_t>(tD->inStride[0]) +
                 inIndex[1] * static_cast<int32_t>(tD->inStride[1]) +
                 inIndex[2] * static_cast<int32_t>(tD->inStride[2]) +
                 inIndex[3] * static_cast<int32_t>(tD->inStride[3]) +
                 inIndex[4] * static_cast<int32_t>(tD->inStride[4]) +
                 inIndex[5] * static_cast<int32_t>(tD->inStride[5]) +
                 inIndex[6] * static_cast<int32_t>(tD->inStride[6]) + inIndex[7]];
        }
    }
}

template <typename T>
__aicore__ inline void PadGradSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD->dimNum; // 维度数

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeDimOne<T>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            mTD->outShape[0], mBlockIdx, blockNum, mTD->inShape[0], mTD->leftPad[0]);
        return;
    }

    uint32_t outputSize = mTD->outShape[0] * mTD->outStride[0];
    if (outputSize == 0) {
        return;
    }

    uint32_t s[8];
    uint32_t m[8];

    for (uint32_t i = 1; i < mDimNum; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD->inStride[i]));
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeDimTwo<T, 2>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            outputSize, mBlockIdx, blockNum, mTD->inStride[1], mTD->inShape[0], mTD->inShape[1], m[1], s[1],
            mTD->leftPad[0], mTD->leftPad[1]);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeDimThree<T, 3>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            outputSize, mBlockIdx, blockNum, mTD->inStride[1], mTD->inStride[2], mTD->inShape[0], mTD->inShape[1],
            mTD->inShape[2], m[1], m[2], s[1], s[2], mTD->leftPad[0], mTD->leftPad[1], mTD->leftPad[2]);
    } else if (mDimNum == 4) {
        Simt::VF_CALL<SimtComputeDimFour<T, 4>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            outputSize, mBlockIdx, blockNum, mTD->inStride[1], mTD->inStride[2], mTD->inStride[3], mTD->inShape[0],
            mTD->inShape[1], mTD->inShape[2], mTD->inShape[3], m[1], m[2], m[3], s[1], s[2], s[3], mTD->leftPad[0],
            mTD->leftPad[1], mTD->leftPad[2], mTD->leftPad[3]);
    } else if (mDimNum == 5) {
        Simt::VF_CALL<SimtComputeDimFive<T, 5>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            outputSize, mBlockIdx, blockNum, mTD->inStride[1], mTD->inStride[2], mTD->inStride[3], mTD->inStride[4],
            mTD->inShape[0], mTD->inShape[1], mTD->inShape[2], mTD->inShape[3], mTD->inShape[4], m[1], m[2], m[3], m[4],
            s[1], s[2], s[3], s[4], mTD->leftPad[0], mTD->leftPad[1], mTD->leftPad[2], mTD->leftPad[3],
            mTD->leftPad[4]);
    } else if (mDimNum == 6) {
        Simt::VF_CALL<SimtComputeDimSix<T, 6>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            tiling, outputSize, mBlockIdx, blockNum, mTD->inShape[0], mTD->inShape[1], mTD->inShape[2], mTD->inShape[3],
            mTD->inShape[4], mTD->inShape[5], m[1], m[2], m[3], m[4], m[5], s[1], s[2], s[3], s[4], s[5]);
    } else if (mDimNum == 7) {
        Simt::VF_CALL<SimtComputeDimSeven<T, 7>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            tiling, outputSize, mBlockIdx, blockNum, mTD->inShape[0], mTD->inShape[1], mTD->inShape[2], mTD->inShape[3],
            mTD->inShape[4], mTD->inShape[5], mTD->inShape[6], m[1], m[2], m[3], m[4], m[5], m[6], s[1], s[2], s[3],
            s[4], s[5], s[6]);
    } else if (mDimNum == 8) {
        Simt::VF_CALL<SimtComputeDimEight<T, 8>>(
            Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM.GetPhyAddr()),
            tiling, outputSize, mBlockIdx, blockNum, mTD->inShape[0], mTD->inShape[1], mTD->inShape[2], mTD->inShape[3],
            mTD->inShape[4], mTD->inShape[5], mTD->inShape[6], mTD->inShape[7], m[1], m[2], m[3], m[4], m[5], m[6],
            m[7], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    }
}
} // namespace PadV3Grad

#endif //  PAD_SIMT_H