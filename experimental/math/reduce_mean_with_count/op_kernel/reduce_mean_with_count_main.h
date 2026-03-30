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

template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::Init(
    GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
    const ReduceMeanWithCountTilingData* tilingData)
{
    const int64_t sn_r = tilingData->sn_r;
    const int64_t sn_a = tilingData->sn_a;

    const int64_t fullCopyBlockLen = sn_a * sn_r * tilingData->sf_AlignedToBlockSizeT;
    const int64_t outBlockLen2 = sn_a * tilingData->sfa_AlignedToBlockSizeT;

    const int64_t fullBlockLen = sn_a * sn_r * tilingData->sf_AlignedToBlockSize;
    const int64_t reduce1BlockLen = sn_a * sn_r * tilingData->sfa_AlignedToBlockSize;
    const int64_t reduce1BlockOutLen = sn_a * sn_r * tilingData->sfa_AlignedToBlockSizeT;
    const int64_t reduce2BlockLen = AscendC::Std::max(2 * tilingData->sfa_AlignedToBlockSize, tilingData->sfr_AlignedToBlockSize);
    const int64_t outBlockLen = sn_a * tilingData->sfa_AlignedToBlockSize;


    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);
    yGM.SetGlobalBuffer((__gm__ T*)y);
    workGlobalMemory.SetGlobalBuffer((__gm__ DTYPE*)workspace);

    if(AscendC::GetBlockIdx()==0) {
        AscendC::Fill<T>(yGM, tilingData->ylen, 0);
        AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    }

    pipe_.InitBuffer(inputQueueX_, SINGLE_BUFFER_NUM, fullCopyBlockLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCount_, SINGLE_BUFFER_NUM, fullCopyBlockLen * sizeof(T));
    pipe_.InitBuffer(inputQueueCountSum_, SINGLE_BUFFER_NUM, fullCopyBlockLen * sizeof(T));
    pipe_.InitBuffer(calcTmpOut, SINGLE_BUFFER_NUM, outBlockLen2 * sizeof(T));

    if constexpr (!std::is_same<T, DTYPE>::value) {
        // 转换类型
        if constexpr (std::is_same<T, bfloat16_t>::value) {
            // bfloat特殊处理
            pipe_.InitBuffer(calcTmp1, fullBlockLen * sizeof(float));
            pipe_.InitBuffer(calcTmp2, fullBlockLen * sizeof(float));
            pipe_.InitBuffer(calcTmp3, fullBlockLen * sizeof(float));
        } else {
            pipe_.InitBuffer(calcTmp1, fullBlockLen * sizeof(DTYPE));
            pipe_.InitBuffer(calcTmp2, fullBlockLen * sizeof(DTYPE));
            pipe_.InitBuffer(calcTmp3, fullBlockLen * sizeof(DTYPE));
        }
    }

    pipe_.InitBuffer(calcTmp4, fullBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp5, fullBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp6, reduce1BlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp7, reduce2BlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp8, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp9, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp10, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp11, 4 * sizeof(uint64_t));


    this->tilingData = tilingData;
    AscendC::SyncAll();
}



template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ClearAccumulatedSum(const WorkBlock &block) {
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp9.Get<DTYPE>();
    DTYPE zero{0};
    AscendC::Duplicate(accumulatedResult, zero, block.snA*tilingData->sfa_AlignedToBlockSize);
    AscendC::Duplicate(lastError, zero, block.snA*tilingData->sfa_AlignedToBlockSize);
}


template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ProcessA()
{
    WorkBlock block;

    const uint64_t sn_a = tilingData->sn_a;
    const uint64_t sn_r = tilingData->sn_r;
    const uint64_t N_a = tilingData->N_a;
    const uint64_t N_r = tilingData->N_r;

    const uint64_t workBegin = tilingData->smallTileLen * AscendC::GetBlockIdx() + 
        AscendC::Std::min(AscendC::GetBlockIdx(), tilingData->bigCores);
    const uint64_t workLen = tilingData->smallTileLen + 
        (AscendC::GetBlockIdx() < tilingData->bigCores ? 1 : 0);
    
    for (uint64_t A = 0; A < N_a; A+=sn_a) {
        block.A = A;
        block.snA = AscendC::Std::min(N_a, A+sn_a)-A;

        ClearAccumulatedSum(block);
        for (uint64_t j = 0, R=workBegin*sn_r; j < workLen && R<N_r; j++, R+=sn_r) {
            block.R = R;
            block.snR = AscendC::Std::min(N_r, R+sn_r)-R;

            CopyIn(block);
            CalcMeanWithCount(block);
            SmallReduce(block);
            BigReduce(block);
            Accumulate(block);
        }
        if(GetBlockNum()>1) {
            ReduceBetweenCore(block);
        }
        if (GetBlockIdx() == 0) {
            CopyOut(block);
        }
    }
}

template <typename T, typename DTYPE, int METHOD, int SMALL_BLOCK_WIDTH, int SMALL_REDUCE_METHOD>
__aicore__ inline void ReduceMeanWithCount<T,DTYPE,METHOD,SMALL_BLOCK_WIDTH,SMALL_REDUCE_METHOD>::ProcessB()
{
    WorkBlock block;

    const uint64_t sn_a = tilingData->sn_a;
    const uint64_t sn_r = tilingData->sn_r;
    const uint64_t N_a = tilingData->N_a;
    const uint64_t N_r = tilingData->N_r;

    const uint64_t workBegin = tilingData->smallTileLen * AscendC::GetBlockIdx() + 
        AscendC::Std::min(AscendC::GetBlockIdx(), tilingData->bigCores);
    const uint64_t workLen = tilingData->smallTileLen + 
        (AscendC::GetBlockIdx() < tilingData->bigCores ? 1 : 0);

    for (uint64_t i=0, A=workBegin*sn_a; i < workLen && A<N_a; i++, A+=sn_a) {
        block.A = A;
        block.snA = AscendC::Std::min(N_a, A+sn_a)-A;
        
        ClearAccumulatedSum(block);
        for (uint64_t R = 0; R < N_r; R+=sn_r) {
            block.R = R;
            block.snR = AscendC::Std::min(N_r, R+sn_r) - R;

            CopyIn(block);
            CalcMeanWithCount(block);
            SmallReduce(block);
            BigReduce(block);
            Accumulate(block);
        }
        CopyOut(block);
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
