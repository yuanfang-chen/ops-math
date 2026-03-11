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
#include "pad_v3_grad_struct.h"

#ifdef __DAV_FPGA__
constexpr int32_t EDGE_THREAD_DIM = 512;
#else
constexpr int32_t EDGE_THREAD_DIM = 2048;
#endif

namespace PadV3Grad {
using namespace AscendC;

template <typename T>
class PadV3GradEdgeSimt {
public:
    __aicore__ inline PadV3GradEdgeSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const PadV3GradACTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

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

template <typename T>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimOne(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, uint32_t outputSize, uint32_t blockIdx, uint32_t blockNum,
    uint32_t inShape0, uint32_t outShape0, int32_t left0, int32_t right0)
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t outIndex0 = idx;
        int32_t inIndex0 = outIndex0 + left0;
        if (inIndex0 < 0 || inIndex0 >= inShape0) {
            outputGM[idx] = 0;
            break;
        }
        T total = 0;
        for (int32_t a0 = (outIndex0 != 0) * left0 + outIndex0; a0 <= inIndex0; ++a0) {
            total += inputGM[a0];
        }
        for (int32_t a0 = inIndex0; a0 <= (outIndex0 == outShape0 - 1) * right0 + inIndex0; ++a0) {
            total += inputGM[a0];
        }
        outputGM[idx] = total - inputGM[inIndex0];
    }
}

template <typename T, int32_t DIM>
__simt_vf__ LAUNCH_BOUND(EDGE_THREAD_DIM) __aicore__ void SimtComputeEdgeDimTwo(
    __gm__ T* inputGM, __gm__ volatile T* outputGM, GM_ADDR tiling, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m0, uint32_t s0)
{
    struct IdxAndTimes {
        uint64_t inGmIdx[3][2];
        uint8_t cnt = 1;
    };

    GET_TILING_DATA_PTR_WITH_STRUCT(PadV3GradACTilingData, tD, tiling);
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        int32_t inIndex[DIM]{0};
        int32_t outIndex[DIM]{0};
        uint32_t yIdx = idx;

        // 计算输出索引
        outIndex[0] = Simt::UintDiv(yIdx, m0, s0);
        outIndex[1] = yIdx - outIndex[0] * static_cast<int32_t>(tD->outStride[0]);
        // 计算当前输出位置在输入的索引
        inIndex[0] = outIndex[0] + static_cast<int32_t>(tD->leftPad[0]);
        inIndex[1] = outIndex[1] + static_cast<int32_t>(tD->leftPad[1]);

        // 判断该点是否被裁剪
        if (inIndex[0] < 0 || inIndex[0] >= static_cast<int32_t>(tD->inShape[0]) || inIndex[1] < 0 ||
            inIndex[1] >= static_cast<int32_t>(tD->inShape[1])) {
            outputGM[idx] = 0;
            break;
        }

        IdxAndTimes inIdxCnt[DIM];
        for (uint8_t i = 0; i < DIM; i++) {
            inIdxCnt[i].inGmIdx[0][0] = inIndex[i]; // in
            inIdxCnt[i].inGmIdx[0][1] = inIndex[i];
            if (tD->leftPad[i] > 0 && outIndex[i] == 0) {
                inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][0] = 0;
                inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][1] = tD->leftPad[i] - 1;
                inIdxCnt[i].cnt++;
            }
            if (tD->rightPad[i] > 0 && outIndex[i] == tD->outShape[i] - 1) {
                inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][0] = tD->outShape[i] + tD->leftPad[i];
                inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][1] = inIdxCnt[i].inGmIdx[inIdxCnt[i].cnt][0] + tD->rightPad[i] - 1;
                inIdxCnt[i].cnt++;
            }
        }

        T total = 0;
        for (uint8_t a0 = 0; a0 < inIdxCnt[0].cnt;) {
            uint64_t start0 = inIdxCnt[0].inGmIdx[a0][0];
            uint64_t end0 = inIdxCnt[0].inGmIdx[a0][1];
            for (uint64_t b0 = start0; b0 <= end0; ++b0) {
                uint64_t a0Offset = b0 * tD->inStride[0];
                for (uint8_t a1 = 0; a1 < inIdxCnt[1].cnt;) {
                    uint64_t start1 = inIdxCnt[1].inGmIdx[a1][0];
                    uint64_t end1 = inIdxCnt[1].inGmIdx[a1][1];
                    for (uint64_t b1 = start1; b1 <= end1; ++b1) {
                        uint64_t a1Offset = a0Offset + b1 * tD->inStride[1];
                        total += inputGM[a1Offset];
                    }
                    ++a1;
                }
            }
            ++a0;
        }
        outputGM[idx] = total;
    }
}

template <typename T>
__aicore__ inline void PadV3GradEdgeSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t mDimNum = mTD_->dimNum;

    if (mDimNum == 1) {
        Simt::VF_CALL<SimtComputeEdgeDimOne<T>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), mTD_->outShape[0], mBlockIdx_, blockNum, mTD_->inShape[0],
            mTD_->outShape[0], mTD_->leftPad[0], mTD_->rightPad[0]);
        return;
    }

    uint32_t outputSize = mTD_->outShape[0] * mTD_->outStride[0];
    if (outputSize == 0) {
        return;
    }

    uint32_t s[8];
    uint32_t m[8];

    for (uint32_t i = 0; i < mDimNum - 1; ++i) {
        GetUintDivMagicAndShift(m[i], s[i], static_cast<uint32_t>(mTD_->outStride[i]));
    }

    if (mDimNum == 2) {
        Simt::VF_CALL<SimtComputeEdgeDimTwo<T, 2>>(
            Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
            (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], s[0]);
    }
    // else if (mDimNum == 3) {
    //     Simt::VF_CALL<SimtComputeEdgeDimThree<T, 3>>(
    //         Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), outputSize, mBlockIdx_, blockNum, mTD_->outStride[0],
    //         mTD_->outStride[1], mTD_->inShape[0], mTD_->inShape[1], mTD_->inShape[2], m[0], m[1], s[0], s[1],
    //         mTD_->leftPad[0], mTD_->leftPad[1], mTD_->leftPad[2]);
    // } else if (mDimNum == 4) {
    //     Simt::VF_CALL<SimtComputeEdgeDimFour<T, 4>>(
    //         Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], s[0], s[1], s[2]);
    // } else if (mDimNum == 5) {
    //     Simt::VF_CALL<SimtComputeEdgeDimFive<T, 5>>(
    //         Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], s[0], s[1], s[2], s[3]);
    // } else if (mDimNum == 6) {
    //     Simt::VF_CALL<SimtComputeEdgeDimSix<T, 6>>(
    //         Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], m[4], s[0], s[1], s[2], s[3], s[4]);
    // } else if (mDimNum == 7) {
    //     Simt::VF_CALL<SimtComputeEdgeDimSeven<T, 7>>(
    //         Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], m[4], m[5], s[0], s[1], s[2], s[3], s[4], s[5]);
    // } else if (mDimNum == 8) {
    //     Simt::VF_CALL<SimtComputeEdgeDimEight<T, 8>>(
    //         Simt::Dim3(EDGE_THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()),
    //         (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), tiling, outputSize, mBlockIdx_, blockNum, m[0], m[1],
    //         m[2], m[3], m[4], m[5], m[6], s[0], s[1], s[2], s[3], s[4], s[5], s[6]);
    // }
}

} // namespace PadV3Grad

#endif // PAD_V3_GRAD_EDGE_SIMT_H