/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file trans_data_nz2nd_with_simt.h
 * \brief kernel of trans_data nz2nd with simt
 */

#ifndef TRANS_DATA_NZ2ND_WITH_SIMT_IMP_H_
#define TRANS_DATA_NZ2ND_WITH_SIMT_IMP_H_

#include "kernel_operator.h"
#include "op_kernel/math_util.h"

namespace TRSD
{
using namespace AscendC;

constexpr int32_t THREAD_DIM = 256;

template <typename T>
class TransNZ2NDWithSIMT
{
public:
    __aicore__ inline TransNZ2NDWithSIMT(){};
    __aicore__ inline void Init(GM_ADDR src, GM_ADDR dst, const TransDataNzToNdTilingData* tilingDataPtr);
    template <typename U>
    __aicore__ inline void Process();

private:
    GlobalTensor<T> inGM_;
    GlobalTensor<T> outGM_;
    const TransDataNzToNdTilingData* tdPtr_ = nullptr;
};

template <typename T>
__aicore__ inline void TransNZ2NDWithSIMT<T>::Init(GM_ADDR src, GM_ADDR dst, const TransDataNzToNdTilingData* tilingDataPtr)
{
    inGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(src));
    outGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dst));
    tdPtr_ = tilingDataPtr;
}

template <typename T, typename U>
__simt_vf__ LAUNCH_BOUND(THREAD_DIM) __aicore__
    void SIMTNZ2NDTrans(__gm__ T* dst, __gm__ T* src, uint64_t shapeSize, U h, U c1, U n1, U n0, U c0,
                                   U hS, U hM, U c1S, U c1M, U n1S, U n1M, U n0S, U n0M)
{
    uint64_t tNum = uint64_t(Simt::GetThreadNum());
    uint64_t blockID = uint64_t(Simt::GetBlockIdx());
    uint64_t bNum = uint64_t(Simt::GetBlockNum());
    U hIdx = 0;
    U c1Idx = 0;
    U n1Idx = 0;
    U n0Idx = 0;
    U c0Idx = 0;
    U inputProdN0 = c0;
    U inputProdN1 = n0 * inputProdN0;
    U inputProdC1 = n1 * inputProdN1;
    U inputProdH = c1 * inputProdC1;

    for (uint64_t idx = Simt::GetThreadIdx() + blockID * tNum; idx < shapeSize; idx += bNum * tNum) {
        U idxU = U(idx);
        hIdx = Simt::UintDiv(idxU, hM, hS);
        idxU -= hIdx * inputProdH;
        c1Idx = Simt::UintDiv(idxU, c1M, c1S);
        idxU -= c1Idx * inputProdC1;
        n1Idx = Simt::UintDiv(idxU, n1M, n1S);
        idxU -= n1Idx * inputProdN1;
        n0Idx = Simt::UintDiv(idxU, n0M, n0S);
        idxU -= n0Idx * inputProdN0;
        c0Idx = idxU;
        U outputIndex = hIdx * inputProdH + n1Idx * n0 * c1 * c0 + n0Idx * c1 * c0 + c1Idx * c0 + c0Idx;
        dst[outputIndex] = src[idx];    
    }
}

template <typename T>
template <typename U>
__aicore__ inline void TransNZ2NDWithSIMT<T>::Process()
{
    __gm__ T* srcAddr = (__gm__ T*)inGM_.GetPhyAddr();
    __gm__ T* dstAddr = (__gm__ T*)outGM_.GetPhyAddr();

    auto h = U(tdPtr_->h);
    auto c0 = U(tdPtr_->c0);
    auto c1 = U(tdPtr_->c1);
    auto n0 = U(tdPtr_->n0);
    auto n1 = U(tdPtr_->n1);

    // 计算乘积以及快除参数
    U hS = 0;
    U hM = 0;
    U c1S = 0;
    U c1M = 0;
    U n1S = 0;
    U n1M = 0;
    U n0S = 0;
    U n0M = 0;
    uint64_t shapeSize = h * c1 * n1 * n0 * c0;
    GetUintDivMagicAndShift(hM, hS, c1 * n1 * n0 * c0);
    GetUintDivMagicAndShift(c1M, c1S, n1 * n0 * c0);
    GetUintDivMagicAndShift(n1M, n1S, n0 * c0);
    GetUintDivMagicAndShift(n0M, n0S, c0);

    Simt::VF_CALL<SIMTNZ2NDTrans<T, U>>(Simt::Dim3(THREAD_DIM), dstAddr, srcAddr, shapeSize, h, c1, n1, n0, c0,
                                   hS, hM, c1S, c1M, n1S, n1M, n0S, n0M);                              

}

}  // namespace TRSD

#endif  // TRANS_DATA_NZ2ND_WITH_SIMT_IMP_H_
