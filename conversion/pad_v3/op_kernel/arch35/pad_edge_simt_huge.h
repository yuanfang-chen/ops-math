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
 * \file pad_edge_simt_huge.h
 * \brief pad_edge_simt_huge
 */

#ifndef PAD_EDGE_SIMT_HUGE_H
#define PAD_EDGE_SIMT_HUGE_H

#include "pad_common.h"
#include "pad_v3_struct.h"

#ifdef __DAV_FPGA__
constexpr int32_t EDGE_HUGE_THREAD_DIM = 512;
#else
constexpr int32_t EDGE_HUGE_THREAD_DIM = 2048;
constexpr int32_t EDGE_HUGE_HALF_THREAD_DIM = 1024;
constexpr int32_t EDGE_HUGE_QUATER_THREAD_DIM = 512;
#endif

namespace PadV3 {
using namespace AscendC;

template <typename T>
class PadEdgeSimtHuge
{
public:
    __aicore__ inline PadEdgeSimtHuge(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM_;  // GM x
    GlobalTensor<T> mOutputGM_; // GM y

    uint32_t mBlockIdx_;         // 核号
    const PadACTilingData* mTD_; // tilingData
};

template <typename T>
__aicore__ inline void PadEdgeSimtHuge<T>::Init(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, const PadACTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;
    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_HALF_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint64_t inShape0, int64_t left0)
{
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int64_t inIndex0Huge = static_cast<int64_t>(idx) - left0;

        if (inIndex0Huge >= 0 && inIndex0Huge < inShape0) {
            outputGM[idx] = inputGM[inIndex0Huge];
        } else if (inIndex0Huge < 0) {
            outputGM[idx] = inputGM[0];
        } else {
            outputGM[idx] = inputGM[inShape0 - 1];
        }
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_HALF_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint64_t outStride0, uint64_t inShape0, uint64_t inShape1, uint64_t m0, uint64_t s0,
    int64_t left0, int64_t left1)
{
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimTwoHuge[DIM] = {0};

        inIndexDimTwoHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        inIndexDimTwoHuge[1] = dstIdx - inIndexDimTwoHuge[0] * static_cast<int64_t>(outStride0);

        inIndexDimTwoHuge[0] -= left0;
        inIndexDimTwoHuge[1] -= left1;

        if (inIndexDimTwoHuge[0] < 0) {
            inIndexDimTwoHuge[0] = 0;
        } else if (inIndexDimTwoHuge[0] >= static_cast<int64_t>(inShape0)) {
            inIndexDimTwoHuge[0] = static_cast<int64_t>(inShape0) - 1;
        }

        if (inIndexDimTwoHuge[1] < 0) {
            inIndexDimTwoHuge[1] = 0;
        } else if (inIndexDimTwoHuge[1] >= static_cast<int64_t>(inShape1)) {
            inIndexDimTwoHuge[1] = static_cast<int64_t>(inShape1) - 1;
        }

        uint64_t inputOffset = uint64_t(inIndexDimTwoHuge[0]) * inShape1 + uint64_t(inIndexDimTwoHuge[1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_HALF_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimThree(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint64_t m0, uint64_t m1, uint64_t s0, uint64_t s1,
    int64_t left0, int64_t left1, int64_t left2)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimThreeHuge[DIM] = {0};

        inIndexDimThreeHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimThreeHuge[0] * static_cast<int64_t>(tD->outStride[0]);
        inIndexDimThreeHuge[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimThreeHuge[1] * static_cast<int64_t>(tD->outStride[1]);
        inIndexDimThreeHuge[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimThreeHuge[i] < static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimThreeHuge[i] = 0;
            } else if (inIndexDimThreeHuge[i] >= static_cast<int64_t>(tD->inShape[i]) + static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimThreeHuge[i] = static_cast<int64_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimThreeHuge[i] -= static_cast<int64_t>(tD->leftPad[i]);
            }
        }

        uint64_t inputOffset = static_cast<uint64_t>(inIndexDimThreeHuge[0]) * tD->inStride[0] +
            static_cast<uint64_t>(inIndexDimThreeHuge[1]) * tD->inStride[1] +
            static_cast<uint64_t>(inIndexDimThreeHuge[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_QUATER_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimFour(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint64_t m0, uint64_t m1, uint64_t m2, uint64_t s0, uint64_t s1, uint64_t s2)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimFourHuge[DIM] = {0};

        inIndexDimFourHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimFourHuge[0] * static_cast<int64_t>(tD->outStride[0]);
        inIndexDimFourHuge[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimFourHuge[1] * static_cast<int64_t>(tD->outStride[1]);
        inIndexDimFourHuge[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimFourHuge[2] * static_cast<int64_t>(tD->outStride[2]);
        inIndexDimFourHuge[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimFourHuge[i] < static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimFourHuge[i] = 0;
            } else if (inIndexDimFourHuge[i] >= static_cast<int64_t>(tD->inShape[i]) + static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimFourHuge[i] = static_cast<int64_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimFourHuge[i] -= static_cast<int64_t>(tD->leftPad[i]);
            }
        }

        uint64_t inputOffset = static_cast<uint64_t>(inIndexDimFourHuge[0]) * tD->inStride[0] +
            static_cast<uint64_t>(inIndexDimFourHuge[1]) * tD->inStride[1] +
            static_cast<uint64_t>(inIndexDimFourHuge[2]) * tD->inStride[2] +
            static_cast<uint64_t>(inIndexDimFourHuge[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_QUATER_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimFive(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3,
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimFiveHuge[DIM] = {0};

        inIndexDimFiveHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimFiveHuge[0] * static_cast<int64_t>(tD->outStride[0]);
        inIndexDimFiveHuge[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimFiveHuge[1] * static_cast<int64_t>(tD->outStride[1]);
        inIndexDimFiveHuge[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimFiveHuge[2] * static_cast<int64_t>(tD->outStride[2]);
        inIndexDimFiveHuge[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimFiveHuge[3] * static_cast<int64_t>(tD->outStride[3]);
        inIndexDimFiveHuge[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimFiveHuge[i] < static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimFiveHuge[i] = 0;
            } else if (inIndexDimFiveHuge[i] >= static_cast<int64_t>(tD->inShape[i]) + static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimFiveHuge[i] = static_cast<int64_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimFiveHuge[i] -= static_cast<int64_t>(tD->leftPad[i]);
            }
        }

        uint64_t inputOffset = static_cast<uint64_t>(inIndexDimFiveHuge[0]) * tD->inStride[0] +
            static_cast<uint64_t>(inIndexDimFiveHuge[1]) * tD->inStride[1] +
            static_cast<uint64_t>(inIndexDimFiveHuge[2]) * tD->inStride[2] +
            static_cast<uint64_t>(inIndexDimFiveHuge[3]) * tD->inStride[3] +
            static_cast<uint64_t>(inIndexDimFiveHuge[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_QUATER_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimSix(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize,
    uint32_t blockIdx, uint32_t blockNum, uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, uint64_t m4,
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t s4)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimSixHuge[DIM] = {0};

        inIndexDimSixHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimSixHuge[0] * static_cast<int64_t>(tD->outStride[0]);
        inIndexDimSixHuge[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimSixHuge[1] * static_cast<int64_t>(tD->outStride[1]);
        inIndexDimSixHuge[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimSixHuge[2] * static_cast<int64_t>(tD->outStride[2]);
        inIndexDimSixHuge[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimSixHuge[3] * static_cast<int64_t>(tD->outStride[3]);
        inIndexDimSixHuge[4] = Simt::UintDiv(dstIdx, m4, s4);
        dstIdx -= inIndexDimSixHuge[4] * static_cast<int64_t>(tD->outStride[4]);
        inIndexDimSixHuge[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimSixHuge[i] < static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimSixHuge[i] = 0;
            } else if (inIndexDimSixHuge[i] >= static_cast<int64_t>(tD->inShape[i]) + static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimSixHuge[i] = static_cast<int64_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimSixHuge[i] -= static_cast<int64_t>(tD->leftPad[i]);
            }
        }

        uint64_t inputOffset = static_cast<uint64_t>(inIndexDimSixHuge[0]) * tD->inStride[0] +
            static_cast<uint64_t>(inIndexDimSixHuge[1]) * tD->inStride[1] +
            static_cast<uint64_t>(inIndexDimSixHuge[2]) * tD->inStride[2] +
            static_cast<uint64_t>(inIndexDimSixHuge[3]) * tD->inStride[3] +
            static_cast<uint64_t>(inIndexDimSixHuge[4]) * tD->inStride[4] +
            static_cast<uint64_t>(inIndexDimSixHuge[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_QUATER_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimSeven(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, uint64_t m4, uint64_t m5,
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t s4, uint64_t s5)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimSevenHuge[DIM] = {0};

        inIndexDimSevenHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimSevenHuge[0] * static_cast<int64_t>(tD->outStride[0]);
        inIndexDimSevenHuge[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimSevenHuge[1] * static_cast<int64_t>(tD->outStride[1]);
        inIndexDimSevenHuge[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimSevenHuge[2] * static_cast<int64_t>(tD->outStride[2]);
        inIndexDimSevenHuge[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimSevenHuge[3] * static_cast<int64_t>(tD->outStride[3]);
        inIndexDimSevenHuge[4] = Simt::UintDiv(dstIdx, m4, s4);
        dstIdx -= inIndexDimSevenHuge[4] * static_cast<int64_t>(tD->outStride[4]);
        inIndexDimSevenHuge[5] = Simt::UintDiv(dstIdx, m5, s5);
        dstIdx -= inIndexDimSevenHuge[5] * static_cast<int64_t>(tD->outStride[5]);
        inIndexDimSevenHuge[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimSevenHuge[i] < static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimSevenHuge[i] = 0;
            } else if (inIndexDimSevenHuge[i] >= static_cast<int64_t>(tD->inShape[i]) + static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimSevenHuge[i] = static_cast<int64_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimSevenHuge[i] -= static_cast<int64_t>(tD->leftPad[i]);
            }
        }

        uint64_t inputOffset = static_cast<uint64_t>(inIndexDimSevenHuge[0]) * tD->inStride[0] +
            static_cast<uint64_t>(inIndexDimSevenHuge[1]) * tD->inStride[1] +
            static_cast<uint64_t>(inIndexDimSevenHuge[2]) * tD->inStride[2] +
            static_cast<uint64_t>(inIndexDimSevenHuge[3]) * tD->inStride[3] +
            static_cast<uint64_t>(inIndexDimSevenHuge[4]) * tD->inStride[4] +
            static_cast<uint64_t>(inIndexDimSevenHuge[5]) * tD->inStride[5] +
            static_cast<uint64_t>(inIndexDimSevenHuge[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_HUGE_QUATER_THREAD_DIM) __aicore__ void SimtComputeEdgeHugeDimEight(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint64_t outputSize,
    uint32_t blockIdx, uint32_t blockNum,
    uint64_t m0, uint64_t m1, uint64_t m2, uint64_t m3, uint64_t m4, uint64_t m5, uint64_t m6,
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t s4, uint64_t s5, uint64_t s6)
{
    GET_TILING_DATA_PTR_WITH_STRUCT(PadACTilingData, tD, tiling);
    for (uint64_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint64_t dstIdx = idx;
        int64_t inIndexDimEightHuge[DIM] = {0};

        inIndexDimEightHuge[0] = Simt::UintDiv(dstIdx, m0, s0);
        dstIdx -= inIndexDimEightHuge[0] * static_cast<int64_t>(tD->outStride[0]);
        inIndexDimEightHuge[1] = Simt::UintDiv(dstIdx, m1, s1);
        dstIdx -= inIndexDimEightHuge[1] * static_cast<int64_t>(tD->outStride[1]);
        inIndexDimEightHuge[2] = Simt::UintDiv(dstIdx, m2, s2);
        dstIdx -= inIndexDimEightHuge[2] * static_cast<int64_t>(tD->outStride[2]);
        inIndexDimEightHuge[3] = Simt::UintDiv(dstIdx, m3, s3);
        dstIdx -= inIndexDimEightHuge[3] * static_cast<int64_t>(tD->outStride[3]);
        inIndexDimEightHuge[4] = Simt::UintDiv(dstIdx, m4, s4);
        dstIdx -= inIndexDimEightHuge[4] * static_cast<int64_t>(tD->outStride[4]);
        inIndexDimEightHuge[5] = Simt::UintDiv(dstIdx, m5, s5);
        dstIdx -= inIndexDimEightHuge[5] * static_cast<int64_t>(tD->outStride[5]);
        inIndexDimEightHuge[6] = Simt::UintDiv(dstIdx, m6, s6);
        dstIdx -= inIndexDimEightHuge[6] * static_cast<int64_t>(tD->outStride[6]);
        inIndexDimEightHuge[DIM - 1] = dstIdx;

        for (int32_t i = 0; i < DIM; i++) {
            if (inIndexDimEightHuge[i] < static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimEightHuge[i] = 0;
            } else if (inIndexDimEightHuge[i] >= static_cast<int64_t>(tD->inShape[i]) + static_cast<int64_t>(tD->leftPad[i])) {
                inIndexDimEightHuge[i] = static_cast<int64_t>(tD->inShape[i]) - 1;
            } else {
                inIndexDimEightHuge[i] -= static_cast<int64_t>(tD->leftPad[i]);
            }
        }

        uint64_t inputOffset = static_cast<uint64_t>(inIndexDimEightHuge[0]) * tD->inStride[0] +
            static_cast<uint64_t>(inIndexDimEightHuge[1]) * tD->inStride[1] +
            static_cast<uint64_t>(inIndexDimEightHuge[2]) * tD->inStride[2] +
            static_cast<uint64_t>(inIndexDimEightHuge[3]) * tD->inStride[3] +
            static_cast<uint64_t>(inIndexDimEightHuge[4]) * tD->inStride[4] +
            static_cast<uint64_t>(inIndexDimEightHuge[5]) * tD->inStride[5] +
            static_cast<uint64_t>(inIndexDimEightHuge[6]) * tD->inStride[6] +
            static_cast<uint64_t>(inIndexDimEightHuge[DIM - 1]);
        outputGM[idx] = inputGM[inputOffset];
    }
}

template <typename T>
__aicore__ inline void PadEdgeSimtHuge<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD_->dimNum;

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimOne<T>>(Simt::Dim3(EDGE_HUGE_HALF_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), mTD_->outShape[0], mBlockIdx_, blockNum, mTD_->inShape[0], mTD_->leftPad[0]);
        return;
    }

    uint64_t outputSize = mTD_->outShape[0] * mTD_->outStride[0];

    uint64_t s[8];
    uint64_t m[8];

    for (uint32_t i = 0; i < mDimNum - 1; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], mTD_->outStride[i]);
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimTwo<T, 2>>(Simt::Dim3(EDGE_HUGE_HALF_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, mTD_->outStride[0], mTD_->inShape[0], mTD_->inShape[1], m[0], s[0], mTD_->leftPad[0], mTD_->leftPad[1]);
    } else if (mDimNum == 3) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimThree<T, 3>>(
            Simt::Dim3(EDGE_HUGE_HALF_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], s[0], s[1], mTD_->leftPad[0], mTD_->leftPad[1],
            mTD_->leftPad[2]);
    } else if (mDimNum == 4) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimFour<T, 4>>(
            Simt::Dim3(EDGE_HUGE_QUATER_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], s[0], s[1], s[2]);
    } else if (mDimNum == 5) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimFive<T, 5>>(
            Simt::Dim3(EDGE_HUGE_QUATER_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3], s[0], s[1], s[2], s[3]);
    } else if (mDimNum == 6) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimSix<T, 6>>(
            Simt::Dim3(EDGE_HUGE_QUATER_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3], m[4], s[0], s[1], s[2], s[3], s[4]);
    } else if (mDimNum == 7) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimSeven<T, 7>>(
            Simt::Dim3(EDGE_HUGE_QUATER_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3], m[4], m[5],
            s[0], s[1], s[2], s[3], s[4], s[5]);
    } else if (mDimNum == 8) {
        Simt::VF_CALL<SimtComputeEdgeHugeDimEight<T, 8>>(
            Simt::Dim3(EDGE_HUGE_QUATER_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()),
            tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1], m[2], m[3],
            m[4], m[5], m[6], s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    }
}
} // namespace PadV3

#endif //  PAD_EDGE_SIMT_HUGE_H