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
    const int64_t n_A = tilingData->method1BlockAxis.ACountForRound[0]+tilingData->method1BlockAxis.ACountForRound[1];
    const int64_t sn_R = tilingData->method1BlockAxis.RCountForCore[1][0]+tilingData->method1BlockAxis.RCountForCore[1][1];
    const int64_t fullInputBlockLen = n_A * sn_R * tilingData->arsFAxis.sf_AlignedToVectorW;
    const int64_t reduce1BlockLen = n_A * sn_R * tilingData->arsFAxis.sfa_AlignedToVectorW;
    const int64_t reduce2BlockLen = 2 * tilingData->arsFAxis.sfa_AlignedToVectorW;
    const int64_t outBlockLen = n_A * tilingData->arsFAxis.sfa_AlignedToVectorW;

    const int64_t blockIdx = AscendC::GetBlockIdx();

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);
    yGM.SetGlobalBuffer((__gm__ T*)y);
    syncGlobalMemory.SetGlobalBuffer((__gm__ int32_t*) workspace);
    if(blockIdx==0) {
        AscendC::Fill<T>(yGM, tilingData->ylen, 0);
    }
    AscendC::Fill<int32_t>(syncGlobalMemory, tilingData->ib/sizeof(int32_t), static_cast<int32_t>(0));
    
    AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);

    workGlobalMemory.SetGlobalBuffer((__gm__ DTYPE*) (workspace+tilingData->ib));
    pipe_.InitBuffer(syncLocalMemory, SINGLE_BUFFER_NUM, 32);

    pipe_.InitBuffer(inputQueueX_, DOUBLE_BUFFER_NUM, fullInputBlockLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCount_, DOUBLE_BUFFER_NUM, fullInputBlockLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCountSum_, DOUBLE_BUFFER_NUM, fullInputBlockLen * sizeof(T));

    if constexpr (!std::is_same<T, DTYPE>::value) {
        // 转换类型
        pipe_.InitBuffer(calcTmp1, fullInputBlockLen * sizeof(DTYPE));
        pipe_.InitBuffer(calcTmp2, fullInputBlockLen * sizeof(DTYPE));
        pipe_.InitBuffer(calcTmp3, fullInputBlockLen * sizeof(DTYPE));
    }

    pipe_.InitBuffer(calcTmp4, fullInputBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp5, fullInputBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp6, reduce1BlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp7, reduce2BlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp8, outBlockLen * sizeof(DTYPE));

    pipe_.InitBuffer(outputQueueY_, DOUBLE_BUFFER_NUM, reduce1BlockLen * sizeof(T));

    this->tilingData = tilingData;
}

__aicore__ inline static uint64_t GetAvailableRCores(const Method1Block &block, const Method1BlockAxis &axis1) {
    const int kSmall = 0;
    bool isBigRRound = block.roundA < axis1.nBigRRounds;
    return !isBigRRound && axis1.RCountForCore[kSmall][kSmall]==0 ? axis1.nBigCores : AscendC::GetBlockNum();
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ClearAccumulatedSum(const Method1Block &block) {
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    AscendC::Duplicate(accumulatedResult, static_cast<DTYPE>(0), block.snA*tilingData->arsFAxis.sfa_AlignedToVectorW);
}


__aicore__ inline static int64_t Get_s_nA(const Method1Block &block, const Method1BlockAxis &axis1) {
    return axis1.ACountForRound[0] + (block.roundA < static_cast<uint64_t>(axis1.nBigARounds) ? axis1.ACountForRound[1]:0);
}
__aicore__ inline static int64_t Get_s_nR(const Method1Block &block, const Method1BlockAxis &axis1) {
    const int kSmall = 0, kBig=1;
    int isBigRRound = block.roundR < static_cast<uint64_t>(axis1.nBigRRounds) ? kBig: kSmall;

    int64_t smallRRoundCount = axis1.RCountForCore[isBigRRound][0];
    int64_t bigRRoundCount = smallRRoundCount + axis1.RCountForCore[isBigRRound][1];

    return block.blockIdx < axis1.nBigCores ? bigRRoundCount: smallRRoundCount;
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ProcessA()
{
    const Method1BlockAxis &axis1 = tilingData->method1BlockAxis;
    Method1Block method1Block;
    uint64_t &roundA = method1Block.roundA;
    uint64_t &roundR = method1Block.roundR;

    method1Block.blockIdx = AscendC::GetBlockIdx();

    for (roundA = 0; roundA < tilingData->n_a; roundA++) {
        method1Block.snA = Get_s_nA(method1Block, tilingData->method1BlockAxis);
        ClearAccumulatedSum(method1Block);
        for (roundR = 0; roundR < tilingData->n_r; roundR++) {
            method1Block.snR = Get_s_nR(method1Block, tilingData->method1BlockAxis);
            uint64_t availableCores = GetAvailableRCores(method1Block, tilingData->method1BlockAxis);
            if(method1Block.snR > 0) {
                CopyInA(method1Block);
                ReduceInsideCore(method1Block);
                if(GetBlockNum()>1) {
                    ReduceBetweenCore(method1Block, availableCores);
                }
                Accumulate(method1Block);
            }
        }
        if (GetBlockIdx() == 0) {
            CopyOutA(method1Block);
        }

    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
