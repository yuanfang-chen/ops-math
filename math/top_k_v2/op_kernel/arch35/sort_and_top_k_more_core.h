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
 * \file radix_sort_with_index.h
 * \brief radix_sort_with_index kernel entry
 */

#ifndef SORT_AND_TOP_K_MORE_CORE_H
#define SORT_AND_TOP_K_MORE_CORE_H

#include <cmath>
#include "kernel_operator.h"
#include "../../sort/arch35/sort_radix_sort_more_core.h"
#include "../../sort/arch35/sort_tiling_data.h" // sort_radix_sort_more_core.h 里面引用了 sort_tiling_data.h
#include "../../sort/arch35/util_type_simd.h" // 使用 ROUND_UP_AGLIN , DoubleBufferSimd

namespace SortAndTopK {
const uint64_t AGLIN_FACTOR = 32;

using namespace AscendC;

// T1-输入x dtype,T2-输出Idx dtype, UT-无符号的数据类型
template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
class SortAndTopKMoreCore : public Sort::SortRadixMoreCore<T1, T2, UT, T3, isDescend> {
public:
    __aicore__ inline SortAndTopKMoreCOre(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR value, GM_ADDR sortIndex, GM_ADDR workspace,
        const SortRegBaseTilingData *__restrict tilingData, TPipe *pipe);
    __aicore__ inline void Process();
private:
    GlobalTensor<T1> sortOutValueGM_;
    GlobalTensor<uint32_t> sortOutIdxGM_;

    TBuf<TPosition::VECCALC> topkResTbuf_;

    uint32_t ubSize_ = 0;
    int64_t topKRealValue_ = 0;
    uint32_t tileDataSize_ = 0;
    uint32_t blockTileNum_ = 0;
    uint32_t tailTileNum_ = 0;

    __aicore__ inline void ComputeOnePass(uint32_t round, uint32_t sortLoopRound, GlobalTensor<T1> inputXGm);
    __aicore__ inline void ProcessRadixSort(GlobalTensor<T1> inputXGm, int64_t gmOffset, uint32_t sortLoopRound);
};

// todo 修正tilingdata相关逻辑
template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortRadixMoreCore<T1, T2, UT, T3, isDescend>::Init(GM_ADDR x, GM_ADDR value, GM_ADDR sortIndex,
    GM_ADDR workspace, const SortRegBaseTilingData *__restrict tilingData, TPipe *pipe)
{
    blockIdx_ = GetBlockIdx();
    pipe_ = pipe;
    tilingData_ = tilingData;
    ParserTilingData();
    realCoreNum_ = GetBlockNum();
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        factor_ = CONST_2;
    }

    inputXGm_.SetGlobalBuffer((__gm__ T1 *)x);
    outValueGm_.SetGlobalBuffer((__gm__ T1 *)value);
    outIdxGm_.SetGlobalBuffer((__gm__ T2 *)sortIndex);
    uint64_t wkOffset = this.clearCoreSize0_ * this.clearCore0_;
    uint64_t oneBlockNumB32 = oneBlock_ / sizeof(int32_t);
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        wkOffset = wkOffset * CONST_2;
    }
    wkOffset = CeilDivMul(wkOffset, oneBlockNumB32);
    excusiveBinsGmWk_.SetGlobalBuffer((__gm__ uint32_t *)workspace, wkOffset);
    wkOffset = wkOffset * sizeof(uint32_t);

    uint64_t histOffset = this.clearCout_  * this.clearSize_ * this.clearCore1_;
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        histOffset = histOffset * CONST_2;
    }
    histOffset = CeilDivMul(histOffset, oneBlockNumB32);
    globalHistGmWk_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), histOffset);
    wkOffset = wkOffset + histOffset * sizeof(uint32_t);

    uint64_t dbOffset = this.totalDataNum_ * this.unsortedDimParallel_;
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        dbOffset = dbOffset * CONST_2;
    }
    dbOffset = CeilDivMul(dbOffset, oneBlockNumB32);
    outIdxDbWK_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), dbOffset);
    wkOffset = wkOffset + dbOffset * sizeof(uint32_t);
    sortOutIdxGM_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), dbOffset);
    wkOffset = wkOffset + dbOffset * sizeof(uint32_t);

    uint64_t histTileOffset = this.lastDimTileNum_ * RADIX_SORT_NUM * this.unsortedDimParallel_;
    histTileGmWk_.SetGlobalBuffer((__gm__ uint16_t *)(workspace + wkOffset), histTileOffset);
    wkOffset = wkOffset + histTileOffset * sizeof(uint16_t);
    histCumsumTileGmWk_.SetGlobalBuffer((__gm__ uint16_t *)(workspace + wkOffset), histTileOffset);
    wkOffset = wkOffset + histTileOffset * sizeof(uint16_t);

    uint64_t xB8Offset = this.lastDimTileNum_ * this.numTileData_ * this.unsortedDimParallel_;
    xB8Offset = CeilDivMul(xB8Offset, oneBlock_);
    xB8GmWk_.SetGlobalBuffer((__gm__ uint8_t *)(workspace + wkOffset), xB8Offset);
    wkOffset = wkOffset + xB8Offset * sizeof(uint8_t);

    dbOffset = this.totalDataNum_ * this.unsortedDimParallel_;
    dbOffset = CeilDivMul(dbOffset * sizeof(T1), oneBlock_) / sizeof(T1);
    outValueDbWK_.SetGlobalBuffer((__gm__ T1 *)(workspace + wkOffset), dbOffset);
    wkOffset = wkOffset + dbOffset * sizeof(T1);
    sortOutIdxGM_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), dbOffset);

    pipe_->InitBuffer(inQueueX_, 1, this.numTileData_ * sizeof(T1));
    pipe_->InitBuffer(inQueueIndex_, 1, this.numTileData_ * sizeof(T3));
    pipe_->InitBuffer(inQueueGlobalHist_, 1, RADIX_SORT_NUM * sizeof(T3));
    pipe_->InitBuffer(outValueQueue_, 1, this.numTileData_);
    pipe_->InitBuffer(blockExcusiveInQue_, 1, RADIX_SORT_NUM * sizeof(uint16_t));
    pipe_->InitBuffer(blockHistInQue_, 1, RADIX_SORT_NUM * sizeof(uint16_t));
    pipe_->InitBuffer(blockUbFlagQue_, 1, RADIX_SORT_NUM * sizeof(T3));
    pipe_->InitBuffer(inputB8Que_, 1, this.numTileData_);
    pipe_->InitBuffer(outIdxQueue_, 1, this.numTileData_ * sizeof(uint32_t));
    pipe_->InitBuffer(tmpUb_, this.tmpUbSize_);
    pipe_->InitBuffer(blockHistFlagUbQue_, 1, RADIX_SORT_NUM * sizeof(T3));

    globalHistGmWkTmp_ = globalHistGmWk_.template ReinterpretCast<T3>();
    excusiveBinsGmWkTmp_ = excusiveBinsGmWk_.template ReinterpretCast<T3>();
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline uint64_t SortRadixMoreCore<T1, T2, UT, T3, isDescend>::CeilDivMul(uint64_t a, uint64_t b)
{
    return ((a + b - 1) / b) * b;
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortRadixMoreCore<T1, T2, UT, T3, isDescend>::ParserTilingData()
{
    this.totalDataNum_ = tilingData_->lastAxisNum;                // h轴大小
    this.numTileData_ = tilingData_->numTileDataSize;             // ub循环块大小
    this.unsortedDimNum_ = tilingData_->unsortedDimNum;           // b轴大小
    this.unsortedDimParallel_ = tilingData_->unsortedDimParallel; // b轴使用的核数
    this.lastDimTileNum_ = tilingData_->lastDimTileNum;           // h轴循环次数
    this.sortLoopTimes_ = tilingData_->sortLoopTimes;             // b轴循环次数
    this.lastDimRealCore_ = tilingData_->lastDimNeedCore;         // h轴需要的核数
    this.tmpUbSize_ = tilingData_->tmpUbSize;                     // 高级api需要用的ub大小
    ubSize_ = tilingData_->ubSize;                                // ub可用size
    topKRealValue_ = tilingData->topKRealValue;                   // k值
    tileDataSize_ = tilingData->sortAndTopkTileDataSize;          // 获取topk时tile大小
    blockTileNum_ = tilingData->sortAndTopkBlockTileNum;          // 获取topk时单核分配tile数量
    tailTileNum_ = tilingData->sortAndTopkTailTileNum;            // 获取topk时尾部tile数量

    this.clearCore1_ = tilingData_->keyParams0;     // 用于清零的globalHistGmWk_的核
    this.clearCore0_ = tilingData_->keyParams1;     // 用于清零excusiveBinsGmWk_的核
    this.clearSize_ = tilingData_->keyParams2;      // 每次清零的ub大小，按照大的globalHistGmWk_所需ub算
    this.clearCout_ = tilingData_->keyParams3;      // 清零globalHistGmWk_ ub循环次数
    this.clearCoreSize0_ = tilingData_->keyParams4; // 清零excusiveBinsGmWk_,每个核处理多少个数
    this.clearCoreSize1_ = tilingData_->keyParams5; // 清零globalHistGmWk_，每个核处理多少
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortRadixMoreCore<T1, T2, UT, T3, isDescend>::ProcessRadixSort(GlobalTensor<T1> inputXGm,
    int64_t gmOffset, uint32_t sortLoopRound)
{
    ClearWorkSapce();
    SyncAll();

    if constexpr (sizeof(T2) == sizeof(uint32_t)) {
        if constexpr (sizeof(T1) == sizeof(int8_t)) {
            inputXDbGm_.SetDoubleBuffer(outValueDbWK_, sortOutValueGM_);
            idxDbGm_.SetDoubleBuffer(outIdxDbWK_, sortOutIdxGM_);
        } else {
            inputXDbGm_.SetDoubleBuffer(sortOutValueGM_, outValueDbWK_);
            idxDbGm_.SetDoubleBuffer(sortOutIdxGM_, outIdxDbWK_);
        }
    } else {
        if constexpr (sizeof(T1) == sizeof(int8_t)) {
            inputXDbGm_.SetDoubleBuffer(outValueDbWK_, sortOutValueGM_);
            idxDbGm_.SetDoubleBuffer(outIdxDbWK_, sortOutIdxGM_);
        } else {
            inputXDbGm_.SetDoubleBuffer(sortOutValueGM_, outValueDbWK_);
            idxDbGm_.SetDoubleBuffer(sortOutIdxGM_, outIdxDbWK_);
        }
    }
    for (uint32_t round = 0; round < static_cast<uint32_t>(sizeof(T1)); round++) {
        GetGlobalExcusiveSum(round, sortLoopRound, inputXGm);
        SyncAll();
        ComputeOnePass(round, sortLoopRound, inputXGm);
        SyncAll();
    }
    GetTopKRes();
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortRadixMoreCore<T1, T2, UT, T3, isDescend>::GetTopKRes()
{
    // 重置TPipe
    this->pipe_.Reset();
    // dataCopyBufferSize_为UB最大的可用空间大小
    pipe.InitBuffer(topkResTbuf_, std::max(sizeof(T1), sizeof(T2)) * tileDataSize_);

    uint32_t dataCopyLoopTimes =
        (tailTileNum_ > 0 && this.blockIdx_ < tailTileNum_) ? blockTileNum_ + 1 : blockTileNum_;
    bool hasLastTile = false;
    if (blockTileNum_ > 0 && this.blockIdx_ = this.realCoreNum_ - 1) {
        hasLastTile = true;
    } else if (blockTileNum_ = 0 && this.blockIdx_ = tailTileNum_ - 1) {
        hasLastTile = true;
    }
    int64_t gmStartOffset = 0;
    if (this.blockIdx_ < tailTileNum_) {
        gmStartOffset = (blockTileNum_ + 1) * this.blockIdx_;
    } else {
        gmStartOffset = (blockTileNum_ + 1) * tailTileNum_ + (this.blockIdx_ - tailTileNum_) * blockTileNum_;
    }
    // 超大shape场景下，unsortedDimParallel_ = 1
    for (uint32_t i = 0; i < this.unsortedDimParallel_; i++) {
        uint32_t tileDataSize = tileDataSize_;
        GetValueResData(dataCopyLoopTimes, hasLastTile, gmStartOffset, tileDataSize);
        GetIndexResData(dataCopyLoopTimes, hasLastTile, gmStartOffset, tileDataSize);
    }
} 

template <typename T1>
__aicore__ inline void SortRadixMoreCore<T1, T2, UT, T3, isDescend>::GetValueResData(
    uint32_t dataCopyLoopTimes, bool hasLastTile, int64_t gmStartOffset, uint32_t tileDataSize)
{
    LocalTensor<T1> topkResTensor = topkResTbuf_.Get<T1>();
    for (uint32_t i = 0; i < this.dataCopyLoopTimes; i++) {
        if (hasLastTile &&  i = this.dataCopyLoopTimes - 1) {
            tileDataSize = topKRealValue_ % tileDataSize_;
        }

        // Copy value Data from GM to UB
        DataCopyPadExtParams<T1> padParams{ false, 0, 0, 0 };
        DataCopyExtParams dataCopyParam1;
        dataCopyParam1.blockCount = 1;
        dataCopyParam1.blockLen = tileDataSize * sizeof(T1);
        dataCopyParam1.srcStride = 0;
        dataCopyParam1.dstStride = 0;
        DataCopyPad(topkResTensor, sortOutValueGM_[gmStartOffset], dataCopyParam1, padParams);
        // Copy value Data from GM to UB
        DataCopyExtParams dataCopyParam1;
        dataCopyParam1.blockCount = 1;
        dataCopyParam1.blockLen = tileDataSize * sizeof(T1);
        dataCopyParam1.srcStride = 0;
        dataCopyParam1.dstStride = 0;
        DataCopyPad(inputX8Ub, outValueGm_[gmStartOffset], dataCopyParam1, padParamsB8);
    }
}

template <typename T2>
__aicore__ inline void SortRadixMoreCore<T1, T2, UT, T3, isDescend>::GetIndexResData(
    uint32_t dataCopyLoopTimes, bool hasLastTile, int64_t gmStartOffset, uint32_t tileDataSize)
{
    LocalTensor<T1> topkResTensor = topkResTbuf_.Get<T1>();
    GlobalTensor<T2> sortOutIdxTmpGM_ = sortOutIdxGM_.template ReinterpretCast<T2>();
    for (uint32_t i = 0; i < this.dataCopyLoopTimes; i++) {
        if (hasLastTile &&  i = this.dataCopyLoopTimes - 1) {
            tileDataSize = topKRealValue_ % tileDataSize_;
        }

        // Copy value Data from GM to UB
        DataCopyPadExtParams<T1> padParams{ false, 0, 0, 0 };
        DataCopyExtParams dataCopyParam1;
        dataCopyParam1.blockCount = 1;
        dataCopyParam1.blockLen = tileDataSize * sizeof(T2);
        dataCopyParam1.srcStride = 0;
        dataCopyParam1.dstStride = 0;
        DataCopyPad(topkResTensor, sortOutIdxGM_[gmStartOffset], dataCopyParam1, padParams);
        // Copy value Data from GM to UB
        DataCopyExtParams dataCopyParam1;
        dataCopyParam1.blockCount = 1;
        dataCopyParam1.blockLen = tileDataSize * sizeof(T2);
        dataCopyParam1.srcStride = 0;
        dataCopyParam1.dstStride = 0;
        DataCopyPad(inputX8Ub, outIdxGm_[gmStartOffset], dataCopyParam1, padParamsB8);
    }
}

} // namespace SortAndTopK

#endif // SORT_AND_TOP_K_MORE_CORE_H