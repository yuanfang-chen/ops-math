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

    //计算本轮A坐标
    currentCoreTileALen = roundA < tilingData->outATileInfo.incompleteRound ?
        tilingData->outATileInfo.bigCoreFullTileLen :
        tilingData->outATileInfo.bigCoreIncompleteTileLen;
    int64_t src_a = roundA * tilingData->n_a;


    //计算本核心R坐标

    int64_t tileRLen = roundR < tilingData->outRTileInfo.incompleteRound ? 
        tilingData->outRTileInfo.bigCoreFullTileLen :
        tilingData->outRTileInfo.bigCoreIncompleteTileLen;
    
    int64_t coreBeginR = blockIdx * (tileRLen-1) + std::min(blockIdx, tilingData->bigCoreCount);
    currentCoreTileRLen = tileRLen - (blockIdx < tilingData->bigCoreCount ? 0 : 1);
    int64_t src_r = roundR * tilingData->n_r + coreBeginR;

    for (int64_t i = 0; i <= currentCoreTileALen; i++) {
        for (int64_t j = 0; j <= currentCoreTileRLen; j++) {
            CopyInSmallBlock(xLocal, countLocal, countSumLocal, src_a + i, src_r + j, i, j);
        }
    }

    inputQueueX_.EnQue(xLocal);
    inputQueueX_.EnQue(countLocal);
    inputQueueX_.EnQue(countSumLocal);
}

// 将 GM 中的[src_a][src_r]对应的3个小块复制到localtensor中
template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyInSmallBlock(
    AscendC::LocalTensor<T>& x, AscendC::LocalTensor<T>& count, AscendC::LocalTensor<T>& count_sum, int64_t src_outer_a,
    int64_t src_outer_r, int64_t dst_outer_a, int64_t dst_outer_r)
{
    // 计算xGM对应的小块开始地址

    bool incomplete = false;
    int64_t gmBeginPosition = GetGMBeginPosition(
        &this->tilingData->bigBlockACoordInfo, &this->tilingData->bigBlockRCoordInfo, src_outer_a, src_outer_r,
        incomplete);
    
    this->currentSmallBlockInputLen = incomplete ? this->tilingData->incompleteSmallBlockInputLen : this->tilingData->smallBlockInputLen;
    DataCopyExtParams dataCopyExtParams{
        1,
        this->currentSmallBlockInputLen*sizeof(T),
        0, 0, 0};
    DataCopyPadExtParams<T> dataCopyPadExtParams{
        !incomplete,
        0,                                                             // left
        incomplete ? this->tilingData->incompleteSmallBlockPadLen : 0, // right
        static_cast<T>(0)};
    int64_t localBeginPosition =
        (dst_outer_a * currentCoreTileRLen + dst_outer_r) * this->tilingData->smallBlockInputLenAligned;

    AscendC::DataCopyPad(x[localBeginPosition], xGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
    AscendC::DataCopyPad(count[localBeginPosition], countGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);

    dataCopyPadExtParams.paddingValue = static_cast<T>(1);
    AscendC::DataCopyPad(
        count_sum[localBeginPosition], countSumGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyOutSmallBlock(int32_t dst_outer_a)
{
    // 计算xGM对应的小块开始地址
    bool incomplete = false;
    (void)GetInputGMPositionOnAxis(&tilingData->bigBlockACoordInfo, dst_outer_a, incomplete);
    
    int64_t localBeginPosition = dst_outer_a * tilingData->smallBlockInputLenAligned;
    

    // AscendC::DataCopyPad(
    //     count_sum[localBeginPosition], countSumGm[gmBeginPosition], dataCopyExtParams, dataCopyPadExtParams);
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::CopyOutA(int32_t roundA)
{
    for (int64_t i = 0; i <= currentCoreTileALen; i++) {
        CopyOutSmallBlock(roundA * tilingData->n_a);
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_COPY_H__
