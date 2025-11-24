/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file tile_custom.h
 * \brief
 */
#ifndef __TILE_CUSTOM_H__
#define __TILE_CUSTOM_H__

#include "kernel_operator.h"
#include "tile_custom_tiling_data.h"
#include "tile_custom_tiling_key.h"

namespace NsTileCustom {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class KernelTileCustom
{
public:
    __aicore__ inline KernelTileCustom(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t totalIn, uint32_t totalOut, uint32_t tileNum,
                                                    uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                                                    uint32_t mN, uint32_t mC, uint32_t mH, uint32_t mW);


    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t MapOutToIn(uint32_t outIndex);

    __aicore__ inline void ComputeOneTile(uint32_t outStart, uint32_t len);

private:
    TPipe pipe_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;

    GlobalTensor<DTYPE_X> xGm_;
    GlobalTensor<DTYPE_Y> yGm_;

    uint32_t totalIn_;
    uint32_t totalOut_;
    uint32_t tileNum_;
    uint32_t blockStartOut_;
    uint32_t blockOutLen_;
    uint32_t tileOutLen_;

    uint32_t n_, c_, h_, w_;
    uint32_t mN_, mC_, mH_, mW_;

    uint32_t inStrideN_, inStrideC_, inStrideH_, inStrideW_;
    uint32_t outN_, outC_, outH_, outW_;
    uint32_t outStrideN_, outStrideC_, outStrideH_, outStrideW_;
};


template <typename T>
__aicore__ inline void KernelTileCustom<T>::Init(GM_ADDR x, GM_ADDR y, uint32_t totalIn, uint32_t totalOut, uint32_t tileNum,
                                                    uint32_t n, uint32_t c, uint32_t h, uint32_t w,
                                                    uint32_t mN, uint32_t mC, uint32_t mH, uint32_t mW)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");

    totalIn_  = totalIn;
    totalOut_ = totalOut;
    tileNum_  = (tileNum == 0) ? 1 : tileNum;

    // block切分：每个block处理一段连续的output
    blockOutLen_ = (totalOut_ + GetBlockNum() - 1) / GetBlockNum(); // ceil
    uint32_t blockIdx = GetBlockIdx();
    blockStartOut_ = blockIdx * blockOutLen_;

    if (blockStartOut_ >= totalOut_) {
        blockOutLen_ = 0;
    } else if (blockStartOut_ + blockOutLen_ > totalOut_) {
        blockOutLen_ = totalOut_ - blockStartOut_;
    }

    // pipeline tile
    tileOutLen_ = (blockOutLen_ + tileNum_ * BUFFER_NUM - 1) / (tileNum_ * BUFFER_NUM);

    // 向量 load/store 16个元素
    const uint32_t align = 16;
    tileOutLen_ = ((tileOutLen_ + align - 1) / align) * align;
    if (tileOutLen_ > blockOutLen_) {
        tileOutLen_ = blockOutLen_;
    }

    xGm_.SetGlobalBuffer((__gm__ DTYPE_X *)x, totalIn_);
    yGm_.SetGlobalBuffer((__gm__ DTYPE_Y *)y, totalOut_);

    pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileOutLen_ * sizeof(DTYPE_Y));

    n_  = n;
    c_  = c;
    h_  = h;
    w_  = w;
    mN_ = mN;
    mC_ = mC;
    mH_ = mH;
    mW_ = mW;

    // input: idx_in = (((n * c_ + c) * h_ + h) * w_ + w)
    inStrideN_ = c_ * h_ * w_;
    inStrideC_ = h_ * w_;
    inStrideH_ = w_;
    inStrideW_ = 1;

    // output shape = in_shape * multiples（逐轴相乘）
    outN_ = n_ * mN_;
    outC_ = c_ * mC_;
    outH_ = h_ * mH_;
    outW_ = w_ * mW_;

    outStrideN_ = outC_ * outH_ * outW_;
    outStrideC_ = outH_ * outW_;
    outStrideH_ = outW_;
    outStrideW_ = 1;
}

template <typename T>
 __aicore__ inline uint32_t KernelTileCustom<T>::MapOutToIn(uint32_t outIndex)
{
        uint32_t n_out = outIndex / outStrideN_;
        uint32_t rem   = outIndex % outStrideN_;

        uint32_t c_out = rem / outStrideC_;
        rem            = rem % outStrideC_;

        uint32_t h_out = rem / outStrideH_;
        uint32_t w_out = rem % outStrideH_;  // outStrideW_ == 1

        uint32_t n_in = (n_  == 0) ? 0 : (n_out % n_);
        uint32_t c_in = (c_  == 0) ? 0 : (c_out % c_);
        uint32_t h_in = (h_  == 0) ? 0 : (h_out % h_);
        uint32_t w_in = (w_  == 0) ? 0 : (w_out % w_);

        return (((n_in * c_ + c_in) * h_ + h_in) * w_ + w_in);
}

template <typename T>
__aicore__ inline void KernelTileCustom<T>::ComputeOneTile(uint32_t outStart, uint32_t len)
{
    LocalTensor<DTYPE_Y> yUb = outQueueY_.AllocTensor<DTYPE_Y>();

    for (uint32_t i = 0; i < len; ++i) {
        uint32_t outIdx = outStart + i;
        uint32_t inIdx  = MapOutToIn(outIdx);
        // DTYPE_X xVal = xGm_[inIdx];
        DTYPE_X xVal = xGm_.GetValue(inIdx);
        yUb.SetValue(i, static_cast<DTYPE_Y>(xVal));
    }

    DataCopy(yGm_[outStart], yUb, len);

    outQueueY_.EnQue(yUb);
    LocalTensor<DTYPE_Y> yUbDeq = outQueueY_.DeQue<DTYPE_Y>();
    outQueueY_.FreeTensor(yUbDeq);
}

template <typename T>
__aicore__ inline void KernelTileCustom<T>::Process()
{
    if (blockOutLen_ == 0) {
        return;
    }

    uint32_t loopCount = (blockOutLen_ + tileOutLen_ - 1) / tileOutLen_;

    for (uint32_t i = 0; i < loopCount; ++i) {
        uint32_t curOutStart = blockStartOut_ + i * tileOutLen_;
        uint32_t curLen = tileOutLen_;
        if (curOutStart + curLen > blockStartOut_ + blockOutLen_) {
            curLen = blockStartOut_ + blockOutLen_ - curOutStart;
        }
        ComputeOneTile(curOutStart, curLen);
    }
}

} // namespace NsTileCustom
#endif // TILE_CUSTOM_H