/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _BATCH_TO_SPACE_N_D_SIMT_H_
#define _BATCH_TO_SPACE_N_D_SIMT_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "batch_to_space_nd_tiling_data.h"

namespace B2SNDSIMT {
using namespace AscendC;
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;
constexpr uint32_t HALF_THREAD_NUM_LAUNCH_BOUND = 256;
#else
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 2048;
constexpr uint32_t HALF_THREAD_NUM_LAUNCH_BOUND = 1024;
#endif
template <typename T, typename U>
class BatchToSpaceNDSIMT {
public:
    __aicore__ inline BatchToSpaceNDSIMT(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR block_shape, GM_ADDR crops, GM_ADDR y, const B2SNDSimtTilingData* tilingData);
    __aicore__ inline void Process(GM_ADDR tiling);

private:
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    uint32_t blockIdx_ = 0;
    uint32_t threadNum_;
    const B2SNDSimtTilingData* mTD; // tilingData

    // 分核信息
    uint32_t realCoreNum_;
    uint32_t mainCoreNum_;
    uint64_t perCoreElement_;
    uint64_t curCoreElement_;

    // shape 信息
    U batchSize_; // N
    U channel_;   // C
    U blockDim_;  // C

    __aicore__ inline void ParseSIMTTilingData(const B2SNDSimtTilingData* tilingData);
};

template <typename T, typename U>
__simt_vf__ __aicore__ LAUNCH_BOUND(HALF_THREAD_NUM_LAUNCH_BOUND) void SimtComputeDimOne(
    U batchSize, U channel, uint64_t curCoreElement, U yBaseIdx, U yShape1, U xShape1, U bShape0, U crops0, U m0, U s0,
    U m1, U s1, U m2, U s2, __gm__ T* x, __gm__ volatile T* y)
{
    for (uint64_t idx = Simt::GetThreadIdx(); idx < curCoreElement; idx += Simt::GetThreadNum()) {
        U index = U(yBaseIdx + idx);
        U xIdx = 0;
        U xStride = 1;
        U yIdx = index;

        // 计算remain_shape
        U tmp = Simt::UintDiv(yIdx, m0, s0); // U tmp = yIdx / channel_ ;
        U cOut = yIdx - tmp * channel;
        yIdx = tmp;   // yt
        xIdx += cOut; // xIdx
        xStride *= channel;

        U bIdx = 0; // xb=0
        U bStride = batchSize;
        tmp = Simt::UintDiv(yIdx, m1, s1); // tmp = yIdx / yShape1;

        U indexDivH = yIdx - tmp * yShape1; // indexDivH
        indexDivH += crops0;
        U xCol = Simt::UintDiv(indexDivH, m2, s2); //  U xCol = indexDivH / bShape0; 表示在原来输入中第几列,xs_j
        U indexDivB = indexDivH - xCol * bShape0;  // bs_j
        yIdx = tmp;
        xIdx += xCol * xStride;
        xStride *= xShape1;
        bIdx += indexDivB * bStride;
        bStride *= bShape0;

        xIdx += yIdx * xStride + bIdx * xStride;
        y[index] = x[xIdx];
    }
}

template <typename T, typename U>
__aicore__ inline void BatchToSpaceNDSIMT<T, U>::Init(
    GM_ADDR x, GM_ADDR block_shape, GM_ADDR crops, GM_ADDR y, const B2SNDSimtTilingData* tilingData)
{
    blockIdx_ = GetBlockIdx();
    mTD = tilingData;
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    this->ParseSIMTTilingData(tilingData);
    threadNum_ = HALF_THREAD_NUM_LAUNCH_BOUND;
}

template <typename T, typename U>
__aicore__ inline void BatchToSpaceNDSIMT<T, U>::ParseSIMTTilingData(const B2SNDSimtTilingData* tilingData)
{
    // shape 信息
    batchSize_ = tilingData->input.outShape[0];
    channel_ = tilingData->input.inShape[tilingData->input.rank - 1];
    blockDim_ = tilingData->input.rank - 2;

    // 分核信息
    realCoreNum_ = 5;
    mainCoreNum_ = 2;

    perCoreElement_ = 4;
    if (blockIdx_ >= mainCoreNum_) {
        curCoreElement_ = 2;
    } else {
        curCoreElement_ = 4;
    }
}

template <typename T, typename U>
__aicore__ inline void BatchToSpaceNDSIMT<T, U>::Process(GM_ADDR tiling)
{
    U yBlockOffset = 0;
    if (blockIdx_ >= mainCoreNum_) {
        yBlockOffset = U(mainCoreNum_ * perCoreElement_ + (blockIdx_ - mainCoreNum_) * curCoreElement_);
    } else {
        yBlockOffset = U(blockIdx_ * perCoreElement_);
    }

    // 快速除
    uint32_t s[7];
    uint32_t m[7];

    // 计算remain_shape
    GetUintDivMagicAndShift(m[0], s[0], static_cast<uint32_t>(channel_));
    GetUintDivMagicAndShift(m[1], s[1], static_cast<uint32_t>(mTD->input.inShape[1]));
    GetUintDivMagicAndShift(m[2], s[2], static_cast<uint32_t>(mTD->input.blockShape[0]));

    if (blockDim_ == 1) {
        Simt::VF_CALL<SimtComputeDimOne<T, U>>(
            Simt::Dim3(threadNum_), batchSize_, channel_, curCoreElement_, yBlockOffset, mTD->input.outShape[1],
            mTD->input.inShape[1], mTD->input.blockShape[0], mTD->input.crops[0][0], m[0], s[0], m[1], s[1], m[2], s[2],
            (__gm__ T*)(xGm_.GetPhyAddr()), (__gm__ volatile T*)(yGm_.GetPhyAddr()));
    }
}

} // namespace B2SNDSIMT

#endif // _BATCH_TO_SPACE_N_D_SIMT_H_
