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
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::InitA(
    GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
    const ReduceMeanWithCountTilingData* tilingData)
{
    const int64_t blockIdx = AscendC::GetBlockIdx();

    yGM.SetGlobalBuffer((__gm__ T*)y);
    syncGlobalMemory.SetGlobalBuffer((__gm__ int32_t*) workspace);
    if(blockIdx==0) {
        AscendC::Fill<T>(yGM, tilingData->sssFA, static_cast<T>(0));
        AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::Fill<int32_t>(syncGlobalMemory, tilingData->ib/sizeof(int32_t), static_cast<int32_t>(0));
    }
    AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);




    const size_t kLargerSize = AscendC::Std::max(sizeof(T), sizeof(DTYPE));

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);

    syncGlobalMemory.SetGlobalBuffer((__gm__ int32_t*) workspace);
    workGlobalMemory.SetGlobalBuffer((__gm__ DTYPE*) (workspace+tilingData->ib));
    pipe_.InitBuffer(syncLocalMemory, SINGLE_BUFFER_NUM, 32);

    // 每个小块大小都是 tilingData->smallBlockInputLenAligned
    int64_t coreUBLen;

    // if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_A) {
        // 一轮顺序算R剩余K个，然后二叉树归约R
        // 一轮要求尽可能并行放R

        coreUBLen = tilingData->n_A * tilingData->sn_R * tilingData->sF_Aligned;
    // } else if constexpr (METHOD == REDUCE_MEAN_WITH_COUNT_MEHOD_B) {
    //     // TODO
    //     coreUBLen = tilingData->n_A * tilingData->n_R * tilingData->sF_Aligned;
    // }
    pipe_.InitBuffer(inputQueueX_, DOUBLE_BUFFER_NUM, coreUBLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCount_, DOUBLE_BUFFER_NUM, coreUBLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCountSum_, DOUBLE_BUFFER_NUM, coreUBLen * sizeof(T));

    if constexpr (!std::is_same<T, DTYPE>::value) {
        // 转换类型
        pipe_.InitBuffer(castTmp1, coreUBLen * kLargerSize);
        pipe_.InitBuffer(castTmp2, coreUBLen * kLargerSize);
        pipe_.InitBuffer(castTmp3, coreUBLen * kLargerSize);
    }

    pipe_.InitBuffer(calcTmp1, AscendC::Std::max<int64_t>(coreUBLen, static_cast<int64_t>(2) * tilingData->sFA_Aligned) * kLargerSize);
    pipe_.InitBuffer(calcTmp2, coreUBLen * kLargerSize);

    const int64_t totalSmallBlockReducedLen = tilingData->sFA_Aligned * tilingData->n_A * tilingData->n_R;
    pipe_.InitBuffer(calcTmpReduce, totalSmallBlockReducedLen * kLargerSize);

    const int64_t totalSmallBlockOutputLen = tilingData->sFA_Aligned * tilingData->n_A;
    pipe_.InitBuffer(outputQueueY_, DOUBLE_BUFFER_NUM, totalSmallBlockOutputLen * sizeof(T));

    this->tilingData = tilingData;
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ProcessA()
{
    for (int roundA = 0; roundA < tilingData->aRounds; roundA++) {
        for (int roundR = 0; roundR < tilingData->rRounds; roundR++) {
            CopyInA(roundA, roundR);
            ReduceInsideCore();
            if(GetBlockNum()>1) {
                ReduceBetweenCore(roundR);
            }
            if (GetBlockIdx() == 0) {
                CopyOutA(roundA);
            }
        }
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
