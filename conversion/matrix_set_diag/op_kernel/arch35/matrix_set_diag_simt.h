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
 * \file matrix_set_diag_simt.h
 * \brief matrix_set_diag_simt
 */

#ifndef MATRIX_SET_DIAG_SIMT_H
#define MATRIX_SET_DIAG_SIMT_H

#include "matrix_set_diag_tilingdata.h"

constexpr int32_t THREAD_DIM = 2048;

namespace MSD {
using namespace AscendC;

template <typename T>
class MatrixSetDiagSimt {
public:
    __aicore__ inline MatrixSetDiagSimt(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR diagonal, GM_ADDR y, const MatrixSetDiagTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> mInputGM_;    // GM x
    GlobalTensor<T> mDiagonalGM_; // GM diagonal
    GlobalTensor<T> mOutputGM_;   // GM y

    uint32_t mBlockIdx_;                 // 核号
    const MatrixSetDiagTilingData* mTD_; // tilingData
    uint64_t mLastDimsSize_;
    uint64_t mWidth_;
    uint64_t mHeight_;
    uint64_t mDiagLen_;
};

template <typename T>
__aicore__ inline void MatrixSetDiagSimt<T>::Init(
    GM_ADDR x, GM_ADDR diagonal, GM_ADDR y, const MatrixSetDiagTilingData* tilingData)
{
    mBlockIdx_ = GetBlockIdx();
    mTD_ = tilingData;
    mLastDimsSize_ = mTD_->xRowNum * mTD_->xColNum;
    mWidth_ = mTD_->xColNum;
    mHeight_ = mTD_->xRowNum;
    mDiagLen_ = mTD_->diagLen;
    mInputGM_.SetGlobalBuffer((__gm__ T*)x);
    mDiagonalGM_.SetGlobalBuffer((__gm__ T*)diagonal);
    mOutputGM_.SetGlobalBuffer((__gm__ T*)y);
}

template <typename T>
__aicore__ inline void MatrixSetDiagSimt<T>::Process(GM_ADDR tiling)
{
    uint32_t blockNum = GetBlockNum(); // 获取到核数
    if (mBlockIdx_ >= blockNum) {
        return;
    }

    uint32_t outputSize = mTD_->mergeDimSize * mLastDimsSize_;
    if (outputSize == 0) {
        return;
    }
    
    // 快速除
    uint32_t m[3];
    uint32_t s[3];
    GetUintDivMagicAndShift(m[0], s[0], mWidth_);
    GetUintDivMagicAndShift(m[1], s[1], mHeight_);
    GetUintDivMagicAndShift(m[2], s[2], mLastDimsSize_);

    Simt::VF_CALL<SimtCompute<T>>(
        Simt::Dim3(THREAD_DIM), (__gm__ T*)(mInputGM_.GetPhyAddr()), (__gm__ T*)(mDiagonalGM_.GetPhyAddr()),
        (__gm__ volatile T*)(mOutputGM_.GetPhyAddr()), mWidth_, mHeight_, mDiagLen_, outputSize, mBlockIdx_, blockNum, m[0], s[0], m[1], s[1], m[2], s[2]);
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__ void SimtCompute(
    __gm__ T* inputGM, __gm__ T* diagonalGM, __gm__ volatile T* outputGM, uint64_t mWidth_, uint64_t mHeight_, uint64_t mDiagLen_, uint32_t outputSize, uint32_t blockIdx,
    uint32_t blockNum, uint32_t m[0], uint32_t m[0], uint32_t m[1], uint32_t s[1], uint32_t m[2], uint32_t m[2])
{
    for (uint32_t idx = blockIdx * Simt::GetThreadNum() + Simt::GetThreadIdx(); idx < outputSize;
         idx += blockNum * Simt::GetThreadNum()) {
        uint32_t rowIndex = Simt::UintDiv(idx, m[0], m[0]);
        uint32_t h = idx -  rowIndex * mWidth_;
        uint32_t w = rowIndex -  Simt::UintDiv(rowIndex, m[1], s[1]) * mHeight_;
        if (h == w) { // set output from diagonal
            uint32_t c = Simt::UintDiv(idx, m[2], s[2]);
            uint32_t diagIdx = c * mDiagLen_ + h;
            outputGM[idx] = diagonalGM[diagIdx];
        } else { // set output from input
            outputGM[idx] = inputGM[idx];
        }
    }
}

} // namespace MSD
#endif