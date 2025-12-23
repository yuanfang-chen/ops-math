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
 * \file pad_edge_simt.h
 * \brief pad_edge_simt
 */

#ifndef PAD_EDGE_SIMT_H
#define PAD_EDGE_SIMT_H

#include "pad_common.h"
#include "pad_v3_struct.h"

#ifdef __DAV_FPGA__
constexpr int32_t EDGE_THREAD_DIM = 512;
#else
constexpr int32_t EDGE_THREAD_DIM = 2048;
#endif

namespace PadV3 {
using namespace AscendC;

template <typename T>
class PadEdgeSimt
{
public:
    __aicore__ inline PadEdgeSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM_;  // GM x
    GlobalTensor<T> mOutputGM_; // GM y

    uint32_t mBlockIdx_;         // 核号
    const PadACTilingData* mTD_; // tilingData
};

template <typename T>
__aicore__ inline void PadEdgeSimt<T>::Init(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;
    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t inShape0, int32_t left0)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex0 = idx - left0;

        if (inIndex0 >= 0 && inIndex0 < inShape0) {
            outputGM[idx] = inputGM[inIndex0];
        } else if (inIndex0 < 0) {
            outputGM[idx] = inputGM[0];
        } else {
            outputGM[idx] = inputGM[inShape0 - 1];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t outStride0, uint32_t inShape0, uint32_t inShape1, uint32_t m0, uint32_t s0,
    int32_t left0, int32_t left1)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimTwo[DIM] = {0};

        inIndexDimTwo[0] = Simt::UintDiv(dstIdx, m0, s0);
        inIndexDimTwo[1] = dstIdx - inIndexDimTwo[0] * outStride0;

        inIndexDimTwo[0] -= left0;
        inIndexDimTwo[1] -= left1;

        if (inIndexDimTwo[0] < 0) {
            inIndexDimTwo[0] = 0;
        } else if (inIndexDimTwo[0] >= inShape0) {
            inIndexDimTwo[0] = inShape0 - 1;
        }

        if (inIndexDimTwo[1] < 0) {
            inIndexDimTwo[1] = 0;
        } else if (inIndexDimTwo[1] >= inShape1) {
            inIndexDimTwo[1] = inShape1 - 1;
        }

        uint32_t inputOffset = uint32_t(inIndexDimTwo[0]) * inShape1 + uint32_t(inIndexDimTwo[1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t outStride0, uint32_t outStride1, uint32_t inShape0, uint32_t inShape1, uint32_t inShape2,
    uint32_t m0, uint32_t m1, uint32_t s0, uint32_t s1, int32_t left0, int32_t left1, int32_t left2)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimThree[DIM] = {0};

        inIndexDimThree[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimThree[0] * outStride0;
        inIndexDimThree[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimThree[1] * outStride1;
        inIndexDimThree[DIM - 1] = dstIdx;

        inIndexDimThree[0] -= left0;
        inIndexDimThree[1] -= left1;
        inIndexDimThree[DIM - 1] -= left2;

        if (inIndexDimThree[0] < 0) {
            inIndexDimThree[0] = 0;
        } else if (inIndexDimThree[0] >= inShape0) {
            inIndexDimThree[0] = inShape0 - 1;
        }

        if (inIndexDimThree[1] < 0) {
            inIndexDimThree[1] = 0;
        } else if (inIndexDimThree[1] >= inShape1) {
            inIndexDimThree[1] = inShape1 - 1;
        }

        if (inIndexDimThree[DIM - 1] < 0) {
            inIndexDimThree[DIM - 1] = 0;
        } else if (inIndexDimThree[DIM - 1] >= inShape2) {
            inIndexDimThree[DIM - 1] = inShape2 - 1;
        }

        uint32_t inputOffset = uint32_t(inIndexDimThree[0]) * inShape1 * inShape2 + uint32_t(inIndexDimThree[1]) * inShape2 + uint32_t(inIndexDimThree[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t s0, uint32_t s1, uint32_t s2)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimFour[DIM] = {0};

        inIndexDimFour[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimFour[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndexDimFour[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimFour[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndexDimFour[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimFour[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndexDimFour[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimFour[i] < static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimFour[i] = 0;
            } else if (inIndexDimFour[i] >= static_cast<int32_t>(tD->inShape[i]) + static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimFour[i] = static_cast<int32_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimFour[i] -= static_cast<int32_t>(tD->leftPad[i]);
            }
        }

        uint32_t inputOffset = static_cast<uint32_t>(inIndexDimFour[0]) * static_cast<uint32_t>(tD->inStride[0]) +
            static_cast<uint32_t>(inIndexDimFour[1]) * static_cast<uint32_t>(tD->inStride[1]) +
            static_cast<uint32_t>(inIndexDimFour[2]) * static_cast<uint32_t>(tD->inStride[2]) +
            static_cast<uint32_t>(inIndexDimFour[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimFive[DIM] = {0};

        inIndexDimFive[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimFive[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndexDimFive[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimFive[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndexDimFive[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimFive[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndexDimFive[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimFive[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndexDimFive[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimFive[i] < static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimFive[i] = 0;
            } else if (inIndexDimFive[i] >= static_cast<int32_t>(tD->inShape[i]) + static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimFive[i] = static_cast<int32_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimFive[i] -= static_cast<int32_t>(tD->leftPad[i]);
            }
        }

        uint32_t inputOffset = static_cast<uint32_t>(inIndexDimFive[0]) * static_cast<uint32_t>(tD->inStride[0]) +
            static_cast<uint32_t>(inIndexDimFive[1]) * static_cast<uint32_t>(tD->inStride[1]) +
            static_cast<uint32_t>(inIndexDimFive[2]) * static_cast<uint32_t>(tD->inStride[2]) +
            static_cast<uint32_t>(inIndexDimFive[3]) * static_cast<uint32_t>(tD->inStride[3]) +
            static_cast<uint32_t>(inIndexDimFive[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimSix(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3,
    uint32_t s4)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimSix[DIM] = {0};

        inIndexDimSix[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimSix[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndexDimSix[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimSix[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndexDimSix[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimSix[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndexDimSix[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimSix[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndexDimSix[4] = Simt::UintDiv(dstIdx, m4, s4);
        dstIdx -= inIndexDimSix[4] * static_cast<int32_t>(tD->outStride[4]);
        inIndexDimSix[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimSix[i] < static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimSix[i] = 0;
            } else if (inIndexDimSix[i] >= static_cast<int32_t>(tD->inShape[i]) + static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimSix[i] = static_cast<int32_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimSix[i] -= static_cast<int32_t>(tD->leftPad[i]);
            }
        }

        uint32_t inputOffset = static_cast<uint32_t>(inIndexDimSix[0]) * static_cast<uint32_t>(tD->inStride[0]) +
            static_cast<uint32_t>(inIndexDimSix[1]) * static_cast<uint32_t>(tD->inStride[1]) +
            static_cast<uint32_t>(inIndexDimSix[2]) * static_cast<uint32_t>(tD->inStride[2]) +
            static_cast<uint32_t>(inIndexDimSix[3]) * static_cast<uint32_t>(tD->inStride[3]) +
            static_cast<uint32_t>(inIndexDimSix[4]) * static_cast<uint32_t>(tD->inStride[4]) +
            static_cast<uint32_t>(inIndexDimSix[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimSeven(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, uint32_t m5,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4, uint32_t s5)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimSeven[DIM] = {0};

        inIndexDimSeven[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimSeven[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndexDimSeven[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimSeven[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndexDimSeven[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimSeven[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndexDimSeven[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimSeven[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndexDimSeven[4] = Simt::UintDiv(dstIdx, m4, s4);
        dstIdx -= inIndexDimSeven[4] * static_cast<int32_t>(tD->outStride[4]);
        inIndexDimSeven[5] = Simt::UintDiv(dstIdx, m5, s5);
        dstIdx -= inIndexDimSeven[5] * static_cast<int32_t>(tD->outStride[5]);
        inIndexDimSeven[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimSeven[i] < static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimSeven[i] = 0;
            } else if (inIndexDimSeven[i] >= static_cast<int32_t>(tD->inShape[i]) + static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimSeven[i] = static_cast<int32_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimSeven[i] -= static_cast<int32_t>(tD->leftPad[i]);
            }
        }

        uint32_t inputOffset = static_cast<uint32_t>(inIndexDimSeven[0]) * static_cast<uint32_t>(tD->inStride[0]) +
            static_cast<uint32_t>(inIndexDimSeven[1]) * static_cast<uint32_t>(tD->inStride[1]) +
            static_cast<uint32_t>(inIndexDimSeven[2]) * static_cast<uint32_t>(tD->inStride[2]) +
            static_cast<uint32_t>(inIndexDimSeven[3]) * static_cast<uint32_t>(tD->inStride[3]) +
            static_cast<uint32_t>(inIndexDimSeven[4]) * static_cast<uint32_t>(tD->inStride[4]) +
            static_cast<uint32_t>(inIndexDimSeven[5]) * static_cast<uint32_t>(tD->inStride[5]) +
            static_cast<uint32_t>(inIndexDimSeven[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimEight(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t m4, uint32_t m5, uint32_t m6,
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4, uint32_t s5, uint32_t s6)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t dstIdx = idx;
        int32_t inIndexDimEight[DIM] = {0};

        inIndexDimEight[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimEight[0] * static_cast<int32_t>(tD->outStride[0]);
        inIndexDimEight[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimEight[1] * static_cast<int32_t>(tD->outStride[1]);
        inIndexDimEight[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimEight[2] * static_cast<int32_t>(tD->outStride[2]);
        inIndexDimEight[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimEight[3] * static_cast<int32_t>(tD->outStride[3]);
        inIndexDimEight[4] = Simt::UintDiv(dstIdx, m4, s4);
        dstIdx -= inIndexDimEight[4] * static_cast<int32_t>(tD->outStride[4]);
        inIndexDimEight[5] = Simt::UintDiv(dstIdx, m5, s5);
        dstIdx -= inIndexDimEight[5] * static_cast<int32_t>(tD->outStride[5]);
        inIndexDimEight[6] = Simt::UintDiv(dstIdx, m6, s6);
        dstIdx -= inIndexDimEight[6] * static_cast<int32_t>(tD->outStride[6]);
        inIndexDimEight[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimEight[i] < static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimEight[i] = 0;
            } else if (inIndexDimEight[i] >= static_cast<int32_t>(tD->inShape[i]) + static_cast<int32_t>(tD->leftPad[i])) {
                inIndexDimEight[i] = static_cast<int32_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimEight[i] -= static_cast<int32_t>(tD->leftPad[i]);
            }
        }

        uint32_t inputOffset = static_cast<uint32_t>(inIndexDimEight[0]) * static_cast<uint32_t>(tD->inStride[0]) +
            static_cast<uint32_t>(inIndexDimEight[1]) * static_cast<uint32_t>(tD->inStride[1]) +
            static_cast<uint32_t>(inIndexDimEight[2]) * static_cast<uint32_t>(tD->inStride[2]) +
            static_cast<uint32_t>(inIndexDimEight[3]) * static_cast<uint32_t>(tD->inStride[3]) +
            static_cast<uint32_t>(inIndexDimEight[4]) * static_cast<uint32_t>(tD->inStride[4]) +
            static_cast<uint32_t>(inIndexDimEight[5]) * static_cast<uint32_t>(tD->inStride[5]) +
            static_cast<uint32_t>(inIndexDimEight[6]) * static_cast<uint32_t>(tD->inStride[6]) +
            static_cast<uint32_t>(inIndexDimEight[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T>
__aicore__ inline void PadEdgeSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD_->dimNum;

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeEdgeDimOne<T>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            mTD_->outShape[0], mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->leftPad[0]);
        return;
    }

    uint32_t outputSize = mTD_->outShape[0] * mTD_->outStride[0];

    uint32_t s[8];
    uint32_t m[8];

    for (uint32_t i = 0; i < mDimNum - 1; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD_->outStride[i]));
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeEdgeDimTwo<T, 2>>(Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, mTD_->outStride[0], mTD_->inShape[0], mTD_->inShape[1], m[0], s[0], mTD_->leftPad[0], mTD_->leftPad[1]);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeEdgeDimThree<T, 3>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            outputSize, mBlockIdx_, blockNum, mTD_->outStride[0], mTD_->outStride[1], mTD_->inShape[0],
            mTD_->inShape[1], mTD_->inShape[2], m[0], m[1], s[0], s[1], mTD_->leftPad[0], mTD_->leftPad[1],
            mTD_->leftPad[2]);
    } else if (mDimNum == 4) {
        Simt::VF_CALL<SimtComputeEdgeDimFour<T, 4>>(Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], s[0], s[1], s[2]);
    } else if (mDimNum == 5) {
        Simt::VF_CALL<SimtComputeEdgeDimFive<T, 5>>(Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3], s[0], s[1], s[2], s[3]);
    } else if (mDimNum == 6) {
        Simt::VF_CALL<SimtComputeEdgeDimSix<T, 6>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3], m[4], s[0], s[1], s[2], s[3], s[4]);
    } else if (mDimNum == 7) {
        Simt::VF_CALL<SimtComputeEdgeDimSeven<T, 7>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3], m[4], m[5],
            s[0], s[1], s[2], s[3], s[4], s[5]);
    } else if (mDimNum == 8) {
        Simt::VF_CALL<SimtComputeEdgeDimEight<T, 8>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3],
            m[4], m[5], m[6], s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    }
}
} // namespace PadV3

#endif //  PAD_EDGE_SIMT_H