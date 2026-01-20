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
 * \file matrix_diag_simt.h
 * \brief
 */
#ifndef IM2COL_SIMT_NHWC_H
#define IM2COL_SIMT_NHWC_H

#include <type_traits>
#include "kernel_operator.h"
#include "im2col_tilingdata.h"

namespace Im2ColAsc {
using namespace AscendC;

template <typename T>
class Im2ColSIMT_NHWC {
public:
    __aicore__ inline Im2ColSIMT_NHWC(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const Im2ColSIMTTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    uint32_t blockIdx_ = 0;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    TPipe* pipe_;
    // TQue<QuePosition::VECOUT, 1> outQue_;

    uint32_t threadNum_;

    // 分核信息
    uint32_t realCoreNum_;
    uint32_t mainCoreNum_;
    uint32_t perCoreElement_;
    uint32_t curCoreElement_;

    // shape 信息
    uint32_t batchSize_; // N
    uint32_t channel_;   // C
    uint32_t height_;    // H
    uint32_t width_;     // W

    // kernel 信息
    uint32_t hKSize_;
    uint32_t wKSize_;
    uint32_t hDilation_;
    uint32_t wDilation_;
    uint32_t hStride_;
    uint32_t wStride_;
    uint32_t hPadding_;
    uint32_t wPadding_;

    // 卷积输出shape
    uint32_t convHSize_;
    uint32_t convWSize_;

    uint64_t n_;

    __aicore__ inline void ParseSIMTTilingData(const Im2ColSIMTTilingData* tilingData);
};

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(HALF_THREAD_NUM_LAUNCH_BOUND) void Im2ColSIMTNHWCCompute(
    uint32_t channel, uint32_t height, uint32_t width, uint32_t hKSize, uint32_t wKSize,
    uint32_t hDilation, uint32_t wDilation, uint32_t hStride, uint32_t wStride, uint32_t hPadding, uint32_t wPadding,
    uint32_t convHSize, uint32_t convWSize, uint32_t yBaseIdx, uint32_t curCoreElement, __gm__ T* x,
    __gm__ volatile T* y)
{
    for (uint32_t idx = Simt::GetThreadIdx(); idx < curCoreElement; idx += Simt::GetThreadNum()) {
        uint64_t index = yBaseIdx + idx;
        // 计算 index 在卷积输出shape的位置
        uint32_t c_out = index % channel;
        uint32_t w_out = (index / (channel * hKSize * wKSize)) % convWSize;
        uint32_t h_out = (index / (channel * hKSize * wKSize) / convWSize) % convHSize;
        uint32_t b_out = index / (channel * hKSize * wKSize) / convWSize / convHSize;
        // 计算 index在卷积核中的相对位置
        uint32_t k_idx = index % (channel * hKSize * wKSize);
        uint32_t k_w = (k_idx / channel) % wKSize;
        uint32_t k_h = (k_idx / channel / wKSize) % hKSize;
        // 把输出坐标映射回输入坐标
        uint32_t im_row = h_out * hStride - hPadding + k_h * hDilation;
        uint32_t im_col = w_out * wStride - wPadding + k_w * wDilation;
        if (im_row >= 0 && im_row < height && im_col >= 0 && im_col < width) {
            y[index] = x[b_out * height * width * channel + im_row * width * channel + im_col * channel + c_out];
        }else{
            y[index] = 0;
        }
    }
}

template <typename T>
__aicore__ inline void Im2ColSIMT_NHWC<T>::Init(
    GM_ADDR x, GM_ADDR y, const Im2ColSIMTTilingData* tilingData, TPipe* pipe)
{
    blockIdx_ = GetBlockIdx();
    pipe_ = pipe;
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    this->ParseSIMTTilingData(tilingData);
    threadNum_ = HALF_THREAD_NUM_LAUNCH_BOUND;
}

template <typename T>
__aicore__ inline void Im2ColSIMT_NHWC<T>::ParseSIMTTilingData(const Im2ColSIMTTilingData* tilingData)
{
    // shape 信息
    batchSize_ = tilingData->input.N;
    channel_ = tilingData->input.C;
    height_ = tilingData->input.H;
    width_ = tilingData->input.W;

    // kernel 信息
    hKSize_ = tilingData->input.hKernelSize;
    wKSize_ = tilingData->input.wKernelSize;
    hDilation_ = tilingData->input.hDilation;
    wDilation_ = tilingData->input.wDilation;
    hStride_ = tilingData->input.hStride;
    wStride_ = tilingData->input.wStride;
    hPadding_ = tilingData->input.hPaddingBefore;
    wPadding_ = tilingData->input.wPaddingBefore;

    // 卷积输出shape
    convHSize_ = tilingData->convHSize;
    convWSize_ = tilingData->convWSize;

    // 分核信息
    realCoreNum_ = tilingData->realCoreNum;
    mainCoreNum_ = tilingData->mainCoreNum;

    perCoreElement_ = tilingData->blockFactor;
    if (blockIdx_ >= mainCoreNum_) {
        curCoreElement_ = tilingData->blockTailFactor;
    } else {
        curCoreElement_ = tilingData->blockFactor;
    }
    n_ = batchSize_ * channel_ * hKSize_ * wKSize_ * convHSize_ * convWSize_;
    // printf(
    // "[simt NHWC ParseSIMTTilingData] batchSize: %u, channel: %u, height: %u, width: %u \n", batchSize_, channel_, height_,
    // width_);
    // printf("[simt NHWC ParseSIMTTilingData] hKSize: %u, wKSize: %u \n", hKSize_, wKSize_);
    // printf("[simt NHWC ParseSIMTTilingData] hDilation: %u, wDilation: %u \n", hDilation_, wDilation_);
    // printf("[simt NHWC ParseSIMTTilingData] hStride: %u, wStride: %u \n", hStride_, wStride_);
    // printf("[simt NHWC ParseSIMTTilingData] hPadding: %u, wPadding: %u \n", hPadding_, wPadding_);
    // printf("[simt NHWC ParseSIMTTilingData] convHSize: %u, convWSize: %u \n", convHSize_, convWSize_);
    // printf("[simt NHWC ParseSIMTTilingData] tilingData->blockFactor: %u, tilingData->blockTailFactor: %u \n", tilingData->blockFactor, tilingData->blockTailFactor);
    // printf(
    // "[simt NHWC ParseSIMTTilingData] realCoreNum_: %u, mainCoreNum_: %u, perCoreElement_: %u, curCoreElement_: %u \n", realCoreNum_, mainCoreNum_, perCoreElement_,
    // curCoreElement_);
}

template <typename T>
__aicore__ inline void Im2ColSIMT_NHWC<T>::Process()
{
    if (blockIdx_ >= realCoreNum_) {
        return;
    }
    uint32_t yBlockOffset = 0;
    if (blockIdx_ >= mainCoreNum_) {
        yBlockOffset = mainCoreNum_ * perCoreElement_ + (blockIdx_ - mainCoreNum_) * curCoreElement_;
    } else {
        yBlockOffset = blockIdx_ * perCoreElement_;
    }
    if (yBlockOffset + curCoreElement_ > n_){
        curCoreElement_ = n_ >= yBlockOffset ? n_ - yBlockOffset : 0;
    }

    // SMIT搬移
    Simt::VF_CALL<Im2ColSIMTNHWCCompute<T>>(
        Simt::Dim3(threadNum_), channel_, height_, width_, hKSize_, wKSize_, hDilation_, wDilation_, hStride_,
        wStride_, hPadding_, wPadding_, convHSize_, convWSize_, yBlockOffset, curCoreElement_,
        (__gm__ T*)(xGm_.GetPhyAddr()), (__gm__ volatile T*)(yGm_.GetPhyAddr()));
}
} // namespace Im2ColAsc
#endif // MATRIX_DIAG_SIMT_H