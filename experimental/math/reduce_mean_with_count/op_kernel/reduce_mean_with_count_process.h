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
 * \file reduce_mean_with_count_process.h
 * \brief Process control operations for reduce_mean_with_count
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
#define __REDUCE_MEAN_WITH_COUNT_PROCESS_H__

#include "reduce_mean_with_count.h"

namespace NsReduceMeanWithCount {

template <typename T, typename DTYPE>
template <int METHOD>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::Init(
    GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
    const ReduceMeanWithCountTilingData* tilingData)
{
    int64_t blockIdx = AscendC::GetBlockIdx();

    if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_A) {
        // 顺序算R剩余K个，然后二叉树归约R
        // 要求尽可能并行放R
    } else if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_B) {
        //
    }

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);
    yGM.SetGlobalBuffer((__gm__ T*)y);

    workGlobalMemory.SetGlobalBuffer((__gm__ T*)workspace);

    // 每个小块大小都是 tilingData->smallBlockInputLenAligned
    const int64_t totalSmallBlockInputLen = tilingData->smallBlockInputLenAligned * tilingData->n_a * tilingData->n_r;

    pipe_.InitBuffer(inputQueueX_, DOUBLE_BUFFER_NUM, totalSmallBlockInputLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCount_, DOUBLE_BUFFER_NUM, totalSmallBlockInputLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCountSum_, DOUBLE_BUFFER_NUM, totalSmallBlockInputLen * sizeof(T));
    
    if constexpr (!std::is_same<T,DTYPE>::value) {
        pipe_.InitBuffer(castTmp1, totalSmallBlockInputLen * sizeof(DTYPE));
        pipe_.InitBuffer(castTmp2, totalSmallBlockInputLen * sizeof(DTYPE));
        pipe_.InitBuffer(castTmp3, totalSmallBlockInputLen * sizeof(DTYPE));
    }

    pipe_.InitBuffer(calcTmp1, totalSmallBlockInputLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp2, totalSmallBlockInputLen * sizeof(DTYPE));

    const int64_t totalSmallBlockReducedLen = tilingData->innerACntAligned * tilingData->n_a * tilingData->n_r;
    pipe_.InitBuffer(calcTmpReduce, totalSmallBlockReducedLen * sizeof(DTYPE));

    const int64_t totalSmallBlockOutputLen = tilingData->innerACntAligned * tilingData->n_a;
    pipe_.InitBuffer(outputQueueY_, DOUBLE_BUFFER_NUM, totalSmallBlockOutputLen * sizeof(T));
}

template <typename T, typename DTYPE>
template <int METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE>::Process()
{
    if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_A) {
        for(int a=0; a<tilingData->aRounds; a++) {
            for(int r=0; r<tilingData->rRounds; r++) {
                CopyInA(a, r);
                ReduceInsideCore();
                ReduceBetweenCore();
                // CopyOut(/*参数列表*/);
            }
        }
    } else if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_B) {
        CopyInB(/*参数列表*/);
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
