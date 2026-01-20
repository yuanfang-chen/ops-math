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
 * \file im2col_simt.h
 * \brief
 */
#ifndef IM2COL_SIMT_NCHW_H
#define IM2COL_SIMT_NCHW_H

#include <type_traits>
#include "kernel_operator.h"
#include "im2col_tilingdata.h"
namespace Im2ColAsc {
using namespace AscendC;
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
constexpr uint32_t HALF_THREAD_NUM_LAUNCH_BOUND = 256;
#else
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 2048;
constexpr uint32_t HALF_THREAD_NUM_LAUNCH_BOUND = 1024;
#endif
template <typename T>
class Im2ColSIMT_NCHW {
    public:
        __aicore__ inline Im2ColSIMT_NCHW(){};
        __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const Im2ColSIMTTilingData* tilingData, TPipe* pipe);
        __aicore__ inline void Process();
    private:
        uint32_t blockIdx_ = 0;
        GlobalTensor<T> xGm_;
        GlobalTensor<T> yGm_;
        TPipe* pipe_;
        uint32_t realCoreNum_;
        uint32_t mainCoreNum_;
        uint32_t perCoreElement_;
        uint32_t curCoreElement_;

        uint32_t batchSize_;//N
        uint32_t channel_;//C
        uint32_t height_;//H
        uint32_t width_;//W

        uint32_t hKSize_;//卷积核高
        uint32_t wKSize_;//卷积核宽

        uint32_t hDilation_;
        uint32_t wDilation_;
        uint32_t hStride_;
        uint32_t wStride_;
        uint32_t hPadding_;
        uint32_t wPadding_;

        uint32_t convHSize_;//卷积输出shape的H大小
        uint32_t convWSize_;//卷积输出shape的w大小

        uint64_t n_;//总数
        uint32_t threadNum_;
        __aicore__ inline void ParseSIMTTilingData(const Im2ColSIMTTilingData* tilingData);
};

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(HALF_THREAD_NUM_LAUNCH_BOUND) void Im2ColSIMTCompute(
    uint32_t yBaseIdx,  uint32_t curCoreElement, uint32_t convHSize, uint32_t convWSize,
    uint32_t wKSize, uint32_t hKSize, uint32_t hStride, uint32_t wStride, uint32_t hPadding, uint32_t wPadding,
    uint32_t hDilation, uint32_t wDilation, uint32_t height, uint32_t width,
    uint32_t magic0, uint32_t shift0, uint32_t magic1, uint32_t shift1, uint32_t magic2, uint32_t shift2, uint32_t magic3, uint32_t shift3,
    __gm__ T* x, __gm__ volatile T* y)
{
    for (uint32_t idx = Simt::GetThreadIdx(); idx < curCoreElement; idx += Simt::GetThreadNum()) {
        //c = a - (a // b) * b
        uint32_t yIdx = yBaseIdx + idx;
        uint32_t yIdxH = Simt::UintDiv(yIdx, magic1, shift1);
        uint32_t kIdx = Simt::UintDiv(yIdxH, magic0, shift0);
        uint32_t wOut = yIdx - yIdxH * convWSize;
        //uint32_t hOut = yIdxH - (yIdxH / convHSize) * convHSize;
        uint32_t hOut = yIdxH - kIdx * convHSize;

        //该索引在当前卷积核中的哪个位置  b * c * kernelsize *kernelsize
        uint32_t kIdxH = Simt::UintDiv(kIdx, magic3, shift3);
        uint32_t batchAndChannel = Simt::UintDiv(kIdxH, magic2, shift2);
        uint32_t kW = kIdx - kIdxH * wKSize;
        uint32_t kH = kIdxH - batchAndChannel * hKSize;

        //该索引在输入shape上的具体位置
        uint32_t imRow = hOut * hStride - hPadding + kH * hDilation;
        uint32_t imCol = wOut * wStride - wPadding + kW * wDilation;

        y[yIdx] = imRow >= 0 && imRow < height && imCol >= 0 && imCol < width ? x[(batchAndChannel * height + imRow) * width + imCol] : 0;
        // if (imRow >= 0 && imRow < height && imCol >= 0 && imCol < width) {
        //     uint32_t xIdx = (batchAndChannel * height + imRow) * width + imCol;
        //     y[yIdx] = x[xIdx];
        // }
        // else {
        //     y[yIdx] = 0;
        // }
    }
}

template <typename T>
__aicore__ inline void Im2ColSIMT_NCHW<T>::Init(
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
__aicore__ inline void Im2ColSIMT_NCHW<T>::ParseSIMTTilingData(const Im2ColSIMTTilingData* tilingData)
{
    realCoreNum_ = tilingData->realCoreNum;
    mainCoreNum_ = tilingData->mainCoreNum;
    perCoreElement_ = tilingData->blockFactor;
    batchSize_ = tilingData->input.N;
    channel_ = tilingData->input.C;
    height_ = tilingData->input.H;
    width_ = tilingData->input.W;
    hKSize_ = tilingData->input.hKernelSize;
    wKSize_ = tilingData->input.wKernelSize;
    hDilation_ = tilingData->input.hDilation;
    wDilation_ = tilingData->input.wDilation;
    hStride_ = tilingData->input.hStride;
    wStride_ = tilingData->input.wStride;
    hPadding_ = tilingData->input.hPaddingBefore;
    wPadding_ = tilingData->input.wPaddingBefore;
    convHSize_ = tilingData->convHSize;
    convWSize_ = tilingData->convWSize;
    if (blockIdx_ >= mainCoreNum_) {
        curCoreElement_ = tilingData->blockTailFactor;
    } else {
        curCoreElement_ = tilingData->blockFactor;
    }
    n_ = batchSize_ * channel_ * hKSize_ * wKSize_ * convHSize_ * convWSize_;

}

template <typename T>
__aicore__ inline void Im2ColSIMT_NCHW<T>::Process()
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
    //快速除
    uint32_t magic0 = 0;
    uint32_t shift0 = 0;
    uint32_t magic1 = 0;
    uint32_t shift1 = 0;
    uint32_t magic2 = 0;
    uint32_t shift2 = 0;
    uint32_t magic3 = 0;
    uint32_t shift3 = 0;
    GetUintDivMagicAndShift(magic0, shift0, convHSize_);
    GetUintDivMagicAndShift(magic1, shift1, convWSize_);
    GetUintDivMagicAndShift(magic2, shift2, hKSize_);
    GetUintDivMagicAndShift(magic3, shift3, wKSize_);
    //SMIT搬移
    Simt::VF_CALL<Im2ColSIMTCompute<T>>(
        Simt::Dim3(threadNum_), yBlockOffset, curCoreElement_, convHSize_, convWSize_,
    wKSize_, hKSize_, hStride_, wStride_, hPadding_, wPadding_, hDilation_, wDilation_, height_, width_,
    magic0, shift0, magic1, shift1, magic2, shift2, magic3, shift3,
    (__gm__ T*) (xGm_.GetPhyAddr()), (__gm__ volatile T*) (yGm_.GetPhyAddr()));
}
}// namespace Im2ColAsc
#endif // IM2COL_SIMT_NCHW_H