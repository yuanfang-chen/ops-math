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
 * \file reduce_mean_with_count.h
 * \brief Main class definition for reduce_mean_with_count
 */
#ifndef __REDUCE_MEAN_WITH_COUNT_H__
#define __REDUCE_MEAN_WITH_COUNT_H__

#include "kernel_operator.h"
#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_mean_with_count_tiling_data.h"
#include "reduce_mean_with_count_tiling_key.h"

namespace NsReduceMeanWithCount {

using namespace AscendC;

constexpr static const int32_t DOUBLE_BUFFER_NUM = 2;
constexpr static const int32_t SINGLE_BUFFER_NUM = 1;

template <typename T, typename DTYPE=T>
class ReduceMeanWithCount {
public:
    __aicore__ inline ReduceMeanWithCount(){};

    __aicore__ inline void InitA(
        GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
        const ReduceMeanWithCountTilingData* tilingData);

    __aicore__ inline void ProcessA();

    __aicore__ inline void InitB(
        GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
        const ReduceMeanWithCountTilingData* tilingData);

    __aicore__ inline void ProcessB();

private:
    __aicore__ inline void InitCommon(
        GM_ADDR x, GM_ADDR count, GM_ADDR count_sum, GM_ADDR y, GM_ADDR workspace,
        const ReduceMeanWithCountTilingData* tilingData, uint64_t sna, uint64_t snr);

    __aicore__ inline void CopyIn(const Method1Block &block);
    __aicore__ inline void CopyOut(const Method1Block &block);

    __aicore__ inline void ClearAccumulatedSum(const Method1Block &block);

    __aicore__ inline void ReduceInsideCore(const Method1Block &block);

    __aicore__ inline void CalcMeanWithCount(const Method1Block &block);
    __aicore__ inline void SmallReduce(const Method1Block &block);
    __aicore__ inline void BigReduce(const Method1Block &block);
    __aicore__ inline void ReduceBetweenCore(const Method1Block &block);

    __aicore__ inline void Accumulate(const Method1Block &block);


    // SmallReduce的辅助方法
    __aicore__ inline void ProcessSingleReduce(
        int32_t fa, int32_t faAligned, int32_t sfAligned, const Method1Block &block);
    
    __aicore__ inline void ProcessDoubleReduce(
        int32_t fa, int32_t faAligned, int32_t sfAligned, const Method1Block &block);

    __aicore__ inline void ProcessGatherReduce(
        int32_t fa, int32_t faAligned, int32_t sfAligned, const Method1Block &block);

private:
    __aicore__ inline void CopyInSmallBlock(
        AscendC::LocalTensor<T>& x, AscendC::LocalTensor<T>& count, AscendC::LocalTensor<T>& count_sum,
        int64_t GM_offset, int64_t local_offset, int64_t local_len, int64_t sfAligned);
    __aicore__ inline void CopyOutSmallBlock(
        AscendC::LocalTensor<DTYPE> reduceLocalMemory,
        AscendC::LocalTensor<T>& y,
        int64_t GM_offset, int64_t local_offset, int64_t local_len
    );
    __aicore__ inline int64_t GetOutGMOffsetByQ(int64_t Q, bool& incomplete);
    __aicore__ inline int64_t GetInputGMSmallBlockBeginPosition(int64_t GM_Q_A, int64_t GM_Q_R, bool& incomplete);
private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inputQueueX_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inputQueueCount_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> inputQueueCountSum_;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER_NUM> outputQueueY_;

    TBuf<QuePosition::VECCALC> calcTmp1; 
    TBuf<QuePosition::VECCALC> calcTmp2;
    TBuf<QuePosition::VECCALC> calcTmp3;
    TBuf<QuePosition::VECCALC> calcTmp4;
    TBuf<QuePosition::VECCALC> calcTmp5;
    TBuf<QuePosition::VECCALC> calcTmp6;
    TBuf<QuePosition::VECCALC> calcTmp7;
    TBuf<QuePosition::VECCALC> calcTmp8;
    TBuf<QuePosition::VECCALC> calcTmp9;
    TBuf<QuePosition::VECCALC> calcTmp10;
    TBuf<QuePosition::VECCALC> calcTmp11;

    AscendC::GlobalTensor<T> xGm;
    AscendC::GlobalTensor<T> countGm;
    AscendC::GlobalTensor<T> countSumGm;
    AscendC::GlobalTensor<T> yGM;

    AscendC::GlobalTensor<DTYPE> workGlobalMemory;

    const ReduceMeanWithCountTilingData* tilingData;
};

} // namespace NsReduceMeanWithCount

// Include implementation files
#include "reduce_mean_with_count_address_converter.h"
#include "reduce_mean_with_count_copy.h"
#include "reduce_mean_with_count_reduce.h"
#include "reduce_mean_with_count_main.h"

#endif // REDUCE_MEAN_WITH_COUNT_H
