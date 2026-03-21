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
 * \file reduce_mean_with_count_copy.h
 * \brief Data copy operations for reduce_mean_with_count
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_COPY_H__
#define __REDUCE_MEAN_WITH_COUNT_COPY_H__

#include "reduce_mean_with_count.h"

namespace NsReduceMeanWithCount {

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyInA(int32_t roundA, int32_t roundR)
{
    int64_t blockIdx = AscendC::GetBlockIdx();
    AscendC::LocalTensor<T> xLocal = inputQueueX_.AllocTensor<T>();
    AscendC::LocalTensor<T> countLocal = inputQueueCount_.AllocTensor<T>();
    AscendC::LocalTensor<T> countSumLocal = inputQueueCountSum_.AllocTensor<T>();

    // 顺序算R剩余1个，然后放到GM中，原子加，二叉树归约R，再原子加到输出的位置
    // 要求不同核间尽可能并行放R

    // 计算本轮Q_A坐标，方法A中每个核心的Q_A坐标集合相同
    const int64_t roundQ_A_Len = roundA < tilingData->bigRoundA ? tilingData->n_A : tilingData->n_A_small;
    sn_A = roundQ_A_Len;
    int64_t coreQ_a_Begin = roundA * tilingData->n_A;

    // 计算本轮Q_R坐标集合，方法A中每个核心的平均分配Q_R
    const int64_t roundQ_R_Len = roundR < tilingData->bigRoundR ? tilingData->n_R : tilingData->n_R_small;

    int64_t coreBeginR = blockIdx * (tilingData->n_R - 1) + AscendC::Std::min(blockIdx, tilingData->bigCoreR);
    sn_R = blockIdx < GetBlockNum() ? tilingData->sn_R : (tilingData->sn_R - 1);
    int64_t coreQ_r_Begin = roundR * tilingData->n_R + coreBeginR;

    // 拼为连续的小块
    for (int64_t i = 0; i < sn_A; i++) {
        for (int64_t j = 0; j < sn_R; j++) {
            CopyInSmallBlock(xLocal, countLocal, countSumLocal, coreQ_a_Begin + i, coreQ_r_Begin + j, i, j);
        }
    }

    inputQueueX_.EnQue(xLocal);
    inputQueueCount_.EnQue(countLocal);
    inputQueueCountSum_.EnQue(countSumLocal);
}

// 将 GM 中的 Z 小块 复制到localtensor中
// Z块排列为 [QA][QR] | [es][sf]
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyInSmallBlock(
    AscendC::LocalTensor<T>& x, AscendC::LocalTensor<T>& count, AscendC::LocalTensor<T>& count_sum, int64_t GM_Q_A,
    int64_t GM_Q_R, int64_t core_Q_A, int64_t core_Q_R)
{
    // 计算xGM对应的小块开始地址

    bool incomplete = false;
    int64_t gmBeginPosition = GetInputGMSmallBlockBeginPosition(GM_Q_A, GM_Q_R, incomplete);

    int64_t coreSF = incomplete ? this->tilingData->sF_Incomplete : this->tilingData->sF;
    DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(coreSF * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> dataCopyPadExtParams{
        !incomplete,
        0,                                                                            // left
        static_cast<uint8_t>(incomplete ? this->tilingData->sF_IncompletePadLen : 0), // right
        static_cast<T>(0)};
    int64_t localBeginPosition = (core_Q_A * sn_R + core_Q_R) * this->tilingData->sF_Aligned;

    AscendC::DataCopyPad(x[localBeginPosition], xGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
    AscendC::DataCopyPad(count[localBeginPosition], countGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);

    dataCopyPadExtParams.paddingValue = static_cast<T>(1);
    AscendC::DataCopyPad(
        count_sum[localBeginPosition], countSumGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);

    if (incomplete) {
        size_t incompleteAligned = this->tilingData->sF_Incomplete + this->tilingData->sF_IncompletePadLen;
        size_t begin = localBeginPosition + incompleteAligned;
        size_t len = this->tilingData->sF_Aligned - incompleteAligned;
        if (len > 0) {
            AscendC::Duplicate<T>(x[begin], 0, len);
            AscendC::Duplicate<T>(count[begin], 0, len);
            AscendC::Duplicate<T>(count_sum[begin], 1, len);
        }
    } else {
        size_t begin = localBeginPosition + this->tilingData->sF;
        size_t len = this->tilingData->sF_Aligned - this->tilingData->sF;
        if (len > 0) {
            AscendC::Duplicate<T>(x[begin], 0, len);
            AscendC::Duplicate<T>(count[begin], 0, len);
            AscendC::Duplicate<T>(count_sum[begin], 1, len);
        }
    }
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyOutSmallBlock(int64_t GM_Q_A, int32_t core_a)
{
    bool incomplete = false;
    int64_t yGMOffset = GetOutGMOffsetByQ(GM_Q_A, incomplete);

    int64_t localBeginPosition = core_a * tilingData->sF_Aligned;
    size_t length = incomplete ? tilingData->sF_Incomplete : tilingData->sF;

    AscendC::LocalTensor<DTYPE> reduceLocalMemory = calcTmpReduce.Get<DTYPE>()[localBeginPosition];
    DataCopyExtParams dataCopyExtParams{1, static_cast<uint32_t>(length * sizeof(T)), 0, 0, 0};

    if constexpr (!std::is_same<T, DTYPE>::value) {
        AscendC::LocalTensor<T> castTmp1Local = castTmp1.Get<T>();
        AscendC::Cast(castTmp1Local, reduceLocalMemory, RoundMode::CAST_ODD, length);

        AscendC::SetAtomicAdd<DTYPE>();
        AscendC::DataCopyPad(yGM[yGMOffset], castTmp1Local, dataCopyExtParams);
        AscendC::SetAtomicNone();
    } else {
        AscendC::SetAtomicAdd<DTYPE>();
        AscendC::DataCopyPad(yGM[yGMOffset], reduceLocalMemory, dataCopyExtParams);
        AscendC::SetAtomicNone();
    }
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::CopyOutA(int32_t roundA)
{
    for (int64_t core_a = 0; core_a <= sn_A; core_a++) {
        CopyOutSmallBlock(roundA, core_a);
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COPY_H__
