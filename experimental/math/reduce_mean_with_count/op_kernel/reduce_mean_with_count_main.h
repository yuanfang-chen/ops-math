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
    const auto blockNum = AscendC::GetBlockNum();
    const auto n_A = tilingData->n_a;
    const auto sn_R = (tilingData->n_r + blockNum-1) / blockNum;

    const int64_t fullInputBlockLen = n_A * sn_R * tilingData->sf_AlignedToVectorW;
    const int64_t reduce1BlockLen = n_A * sn_R * tilingData->sfa_AlignedToVectorW;
    const int64_t reduce2BlockLen = 2 * tilingData->sfa_AlignedToVectorW;
    const int64_t outBlockLen = n_A * tilingData->sfa_AlignedToVectorW;

    const int64_t blockIdx = AscendC::GetBlockIdx();

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);
    yGM.SetGlobalBuffer((__gm__ T*)y);
    workGlobalMemory.SetGlobalBuffer((__gm__ DTYPE*)workspace);
    if(blockIdx==0) {
        AscendC::Fill<T>(yGM, tilingData->ylen, 0);
        AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    }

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
    pipe_.InitBuffer(calcTmp9, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp10, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp11, 4 * sizeof(uint64_t));

    pipe_.InitBuffer(outputQueueY_, DOUBLE_BUFFER_NUM, reduce1BlockLen * sizeof(T));

    this->tilingData = tilingData;
}


template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ClearAccumulatedSum(const Method1Block &block) {
    LocalTensor<DTYPE> reducedTempTensor = calcTmp6.Get<DTYPE>();
    LocalTensor<DTYPE> accumulatedResult = calcTmp8.Get<DTYPE>();
    LocalTensor<DTYPE> lastError = calcTmp9.Get<DTYPE>();
    DTYPE zero{0};
    AscendC::Duplicate(reducedTempTensor, zero, block.snA * tilingData->n_r *tilingData->sfa_AlignedToVectorW);
    AscendC::Duplicate(accumulatedResult, zero, block.snA*tilingData->sfa_AlignedToVectorW);
    AscendC::Duplicate(lastError, zero, block.snA*tilingData->sfa_AlignedToVectorW);
}


template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ProcessA()
{
    Method1Block method1Block;

    for (uint64_t A = 0; A < tilingData->N_a; A+=tilingData->n_a) {
        method1Block.A = A;
        method1Block.snA = AscendC::Std::min(tilingData->N_a, A+tilingData->n_a)-A;
        ClearAccumulatedSum(method1Block);
        
        for (uint64_t R = 0; R < tilingData->N_r; R+=tilingData->n_r) {
            const uint64_t current_n_r = AscendC::Std::min(tilingData->N_r, R+tilingData->n_r) - R;
            const uint64_t current_sn_r_small = current_n_r / AscendC::GetBlockNum();
            const auto current_big_cores = current_n_r % AscendC::GetBlockNum();

            method1Block.R = R + current_sn_r_small * AscendC::GetBlockIdx() + AscendC::Std::min(static_cast<uint64_t>(AscendC::GetBlockIdx()), current_big_cores);
            method1Block.snR = current_sn_r_small + (AscendC::GetBlockIdx() < current_big_cores ? 1 : 0);

            if(method1Block.snR > 0) {
                CopyIn(method1Block);
                ReduceInsideCore(method1Block);
                Accumulate(method1Block);
            }
        }
        if(GetBlockNum()>1) {
            ReduceBetweenCore(method1Block);
        }
        if (GetBlockIdx() == 0) {
            CopyOut(method1Block);
        }
    }
}


template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::InitB(
    GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
    const ReduceMeanWithCountTilingData* tilingData)
{
    const auto blockNum = AscendC::GetBlockNum();
    const auto sn_A = (tilingData->n_a + blockNum - 1) / blockNum;
    const auto sn_R = tilingData->n_r;

    const int64_t fullInputBlockLen = sn_A * sn_R * tilingData->sf_AlignedToVectorW;
    const int64_t reduce1BlockLen = sn_A * sn_R * tilingData->sfa_AlignedToVectorW;
    const int64_t reduce2BlockLen = 2 * tilingData->sfa_AlignedToVectorW;
    const int64_t outBlockLen = sn_A * tilingData->sfa_AlignedToVectorW;

    const int64_t blockIdx = AscendC::GetBlockIdx();

    xGm.SetGlobalBuffer((__gm__ T*)x);
    countGm.SetGlobalBuffer((__gm__ T*)count);
    countSumGm.SetGlobalBuffer((__gm__ T*)count_sum);
    yGM.SetGlobalBuffer((__gm__ T*)y);
    if(blockIdx==0) {
        AscendC::Fill<T>(yGM, tilingData->ylen, 0);
        AscendC::TEventID eventIdMTE3ToMTE2 = GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIdMTE3ToMTE2);
    }
    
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
    pipe_.InitBuffer(calcTmp9, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp10, outBlockLen * sizeof(DTYPE));
    pipe_.InitBuffer(calcTmp11, 4 * sizeof(uint64_t));

    pipe_.InitBuffer(outputQueueY_, DOUBLE_BUFFER_NUM, reduce1BlockLen * sizeof(T));

    this->tilingData = tilingData;
}

template <typename T, typename DTYPE>
__aicore__ inline void ReduceMeanWithCount<T, DTYPE>::ProcessB()
{
    Method1Block method1Block;

    for (uint64_t A = 0; A < tilingData->N_a; A+=tilingData->n_a) {
        const uint64_t current_n_a = AscendC::Std::min(tilingData->N_a, A+tilingData->n_a) - A;
        const uint64_t current_sn_a_small = current_n_a / AscendC::GetBlockNum();
        const auto current_big_cores = current_n_a % AscendC::GetBlockNum();

        method1Block.A = A + current_sn_a_small * AscendC::GetBlockIdx() + AscendC::Std::min(static_cast<uint64_t>(AscendC::GetBlockIdx()), current_big_cores);
        method1Block.snA = current_sn_a_small + (AscendC::GetBlockIdx() < current_big_cores ? 1 : 0);
        
        if(method1Block.snA > 0) {
            ClearAccumulatedSum(method1Block);
            for (uint64_t R = 0; R < tilingData->N_r; R+=tilingData->n_r) {
                method1Block.R = R;
                method1Block.snR = AscendC::Std::min(tilingData->N_r, R+tilingData->n_r) - R;
                
                if(method1Block.snR > 0) {
                    CopyIn(method1Block);
                    ReduceInsideCore(method1Block);
                    Accumulate(method1Block);
                }
            }
            CopyOut(method1Block);
        }
    }
}

} // namespace NsReduceMeanWithCount

#endif // __REDUCE_MEAN_WITH_COUNT_PROCESS_H__
