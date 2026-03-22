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
    const int64_t n_A = tilingData->method1BlockAxis.ACountForRound[0]+tilingData->method1BlockAxis.ACountForRound[1];
    const int64_t sn_R = tilingData->method1BlockAxis.RCountForCore[1][0]+tilingData->method1BlockAxis.RCountForCore[1][1];

    yGM.SetGlobalBuffer((__gm__ T*)y);
    syncGlobalMemory.SetGlobalBuffer((__gm__ int32_t*) workspace);
    if(blockIdx==0) {
        AscendC::Fill<T>(yGM, tilingData->arsFAxis.sssFA, 0);
        AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);

        AscendC::Fill<int32_t>(syncGlobalMemory, tilingData->ib/sizeof(int32_t), 0);
        
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    }

    const size_t kLargerSize = AscendC::Std::max(sizeof(T), sizeof(DTYPE));

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);

    workGlobalMemory.SetGlobalBuffer((__gm__ DTYPE*) (workspace+tilingData->ib));
    pipe_.InitBuffer(syncLocalMemory, SINGLE_BUFFER_NUM, 32);

    // 每个小块大小都是 sFAligned
    // 一轮顺序算R剩余K个，然后二叉树归约R
    // 一轮要求尽可能并行放R

    int64_t coreUBLen = n_A * sn_R * tilingData->arsFAxis.sF_AlignedToVectorW;

    pipe_.InitBuffer(inputQueueX_, DOUBLE_BUFFER_NUM, coreUBLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCount_, DOUBLE_BUFFER_NUM, coreUBLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCountSum_, DOUBLE_BUFFER_NUM, coreUBLen * sizeof(T));

    if constexpr (!std::is_same<T, DTYPE>::value) {
        // 转换类型
        pipe_.InitBuffer(castTmp1, coreUBLen * kLargerSize);
        pipe_.InitBuffer(castTmp2, coreUBLen * kLargerSize);
        pipe_.InitBuffer(castTmp3, coreUBLen * kLargerSize);
    }

    pipe_.InitBuffer(calcTmp1, AscendC::Std::max<int64_t>(coreUBLen, static_cast<int64_t>(2) * tilingData->arsFAxis.sFA_AlignedToVectorW) * kLargerSize);
    pipe_.InitBuffer(calcTmp2, coreUBLen * kLargerSize);

    const int64_t totalSmallBlockReducedLen = tilingData->arsFAxis.s * (tilingData->method1BlockAxis.ACountForRound[0]+tilingData->method1BlockAxis.ACountForRound[1]) * tilingData->method1BlockAxis.RCountForCompleteRound;
    pipe_.InitBuffer(calcTmpReduce, totalSmallBlockReducedLen * kLargerSize);

    this->tilingData = tilingData;
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ProcessA()
{
    const Method1BlockAxis &axis1 = tilingData->method1BlockAxis;
    Method1Block method1Block;
    uint64_t &roundA = method1Block.roundA;
    uint64_t &roundR = method1Block.roundR;

    method1Block.blockIdx = AscendC::GetBlockIdx();

    for (roundA = 0; roundA < tilingData->method1BlockAxis.ARounds; roundA++) {
        method1Block.sn_A = axis1.get_s_nA(method1Block);
        for (roundR = 0; roundR < tilingData->method1BlockAxis.RRounds; roundR++) {
            method1Block.sn_R = axis1.get_s_nR(method1Block);
            
            CopyInA(method1Block);
            ReduceInsideCore(method1Block);
            if(GetBlockNum()>1) {
                ReduceBetweenCore(method1Block);
            }
            if (GetBlockIdx() == 0) {
                CopyOutA(method1Block);
            }
        }
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
