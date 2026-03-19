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

#ifndef SORT_WITH_INDEX_MULTI_BLOCK_H
#define SORT_WITH_INDEX_MULTI_BLOCK_H

#include "../../sort_with_index/arch35/radix_sort_with_index_multi_block.h"

using namespace AscendC;
using namespace SortWithIndex;

template <typename XType, typename UnsignedType, bool IsDescend, typename XRangeType, typename IndexType>
class SortWithIndexMultiBlock : public SortWithIndex::RadixSortWithIndexMultiBlock<XType, UnsignedType, IsDescend, XRangeType, IndexType> {
public:
    __aicore__ inline SortWithIndexMultiBlock(){}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR sortedIndex,
                                GM_ADDR workspace, const TopKV2TilingDataSimd* tilingData, TPipe* pipe);

private:
    __aicore__ inline void ParserTilingData();
private:
    const TopKV2TilingDataSimd* tilingData_;
};

template <typename XType, typename UnsignedType, bool IsDescend, typename XRangeType, typename IndexType>
__aicore__ inline void SortWithIndexMultiBlock<XType, UnsignedType, IsDescend, XRangeType, IndexType>::Init(
    GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR sortedIndex, GM_ADDR workspace, 
    const TopKV2TilingDataSimd* tilingData, TPipe* pipe)
{
    SortRadixMoreCore::blockIdx_ = GetBlockIdx();
    SortRadixMoreCore::pipe_ = pipe;
    tilingData_ = tilingData;
    ParserTilingData();
    SortRadixMoreCore::realCoreNum_ = GetBlockNum();
    if constexpr (sizeof(XRangeType) == sizeof(int64_t)) { 
        SortRadixMoreCore::factor_ = Sort::CONST_2;
    }
    // 输入输出GlobalTensor初始化
    SortRadixMoreCore::inputXGm_.SetGlobalBuffer((__gm__ XType *)x);
    RadixSortWithIndexMultiBlock::indexGm_.SetGlobalBuffer((__gm__ IndexType *)index);
    SortRadixMoreCore::outValueGm_.SetGlobalBuffer((__gm__ XType *)y);
    RadixSortWithIndexMultiBlock::outIdxGm_.SetGlobalBuffer((__gm__ IndexType *)sortedIndex);

    uint64_t wkOffset = SortRadixMoreCore::clearCoreSize0_ * SortRadixMoreCore::clearCore0_;
    uint64_t oneBlockNumB32 = SortRadixMoreCore::oneBlock_ / sizeof(int32_t); // oneBlock_ = 32
    if constexpr (sizeof(XRangeType) == sizeof(int64_t)) {
        wkOffset = wkOffset * Sort::CONST_2;
    }
    wkOffset = SortRadixMoreCore::CeilDivMul(wkOffset, oneBlockNumB32);
    SortRadixMoreCore::excusiveBinsGmWk_.SetGlobalBuffer((__gm__ uint32_t *)workspace, wkOffset);
    wkOffset = wkOffset * sizeof(uint32_t);

    uint64_t histOffset = SortRadixMoreCore::clearCout_ * SortRadixMoreCore::clearSize_ * SortRadixMoreCore::clearCore1_;
    if constexpr (sizeof(XRangeType) == sizeof(int64_t)) {
        histOffset = histOffset * Sort::CONST_2;
    }
    histOffset = SortRadixMoreCore::CeilDivMul(histOffset, oneBlockNumB32);
    SortRadixMoreCore::globalHistGmWk_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), histOffset);
    wkOffset = wkOffset + histOffset * sizeof(uint32_t);

    uint64_t indexDbOffset = SortRadixMoreCore::totalDataNum_ * SortRadixMoreCore::unsortedDimParallel_;
    indexDbOffset = SortRadixMoreCore::CeilDivMul(indexDbOffset, oneBlockNumB32);
    RadixSortWithIndexMultiBlock::outIdxDbWK_.SetGlobalBuffer((__gm__ IndexType *)(workspace + wkOffset), indexDbOffset);
    wkOffset = wkOffset + indexDbOffset * sizeof(IndexType);

    uint64_t histTileOffset = SortRadixMoreCore::lastDimTileNum_ * Sort::RADIX_SORT_NUM * SortRadixMoreCore::unsortedDimParallel_;
    SortRadixMoreCore::histTileGmWk_.SetGlobalBuffer((__gm__ uint16_t *)(workspace + wkOffset), histTileOffset);
    wkOffset = wkOffset + histTileOffset * sizeof(uint16_t);
    SortRadixMoreCore::histCumsumTileGmWk_.SetGlobalBuffer((__gm__ uint16_t *)(workspace + wkOffset), histTileOffset);
    wkOffset = wkOffset + histTileOffset * sizeof(uint16_t);

    uint64_t xB8Offset = SortRadixMoreCore::lastDimTileNum_ * SortRadixMoreCore::numTileData_ * SortRadixMoreCore::unsortedDimParallel_;
    xB8Offset = SortRadixMoreCore::CeilDivMul(xB8Offset, SortRadixMoreCore::oneBlock_);
    SortRadixMoreCore::xB8GmWk_.SetGlobalBuffer((__gm__ uint8_t *)(workspace + wkOffset), xB8Offset);
    wkOffset = wkOffset + xB8Offset * sizeof(uint8_t);

    uint64_t dbOffset = SortRadixMoreCore::totalDataNum_ * SortRadixMoreCore::unsortedDimParallel_;
    dbOffset = SortRadixMoreCore::CeilDivMul(dbOffset * sizeof(XType), SortRadixMoreCore::oneBlock_) / sizeof(XType);
    SortRadixMoreCore::outValueDbWK_.SetGlobalBuffer((__gm__ XType *)(workspace + wkOffset), dbOffset);

    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::inQueueX_, 1, SortRadixMoreCore::numTileData_ * sizeof(XType));
    SortRadixMoreCore::pipe_->InitBuffer(RadixSortWithIndexMultiBlock::inQueueIndex_, 1, SortRadixMoreCore::numTileData_ * sizeof(IndexType));
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::inQueueGlobalHist_, 1, Sort::RADIX_SORT_NUM * sizeof(XRangeType));
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::outValueQueue_, 1, SortRadixMoreCore::numTileData_);
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::blockExcusiveInQue_, 1, Sort::RADIX_SORT_NUM * sizeof(uint16_t));
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::blockHistInQue_, 1, Sort::RADIX_SORT_NUM * sizeof(uint16_t));
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::blockUbFlagQue_, 1, Sort::RADIX_SORT_NUM * sizeof(XRangeType));
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::inputB8Que_, 1, SortRadixMoreCore::numTileData_);
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::outIdxQueue_, 1, SortRadixMoreCore::numTileData_ * sizeof(uint32_t));
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::tmpUb_, SortRadixMoreCore::tmpUbSize_);
    SortRadixMoreCore::pipe_->InitBuffer(SortRadixMoreCore::blockHistFlagUbQue_, 1, Sort::RADIX_SORT_NUM * sizeof(XRangeType));

    SortRadixMoreCore::globalHistGmWkTmp_ = SortRadixMoreCore::globalHistGmWk_.template ReinterpretCast<XRangeType>();
    SortRadixMoreCore::excusiveBinsGmWkTmp_ = SortRadixMoreCore::excusiveBinsGmWk_.template ReinterpretCast<XRangeType>();  
}

template <typename XType, typename UnsignedType, bool IsDescend, typename XRangeType, typename IndexType>
__aicore__ inline void SortWithIndexMultiBlock<XType, UnsignedType, IsDescend, XRangeType, IndexType>::ParserTilingData()
{
    SortRadixMoreCore::totalDataNum_ = tilingData_->lastAxisNumForSort;                // h轴大小
    SortRadixMoreCore::numTileData_ = tilingData_->numTileDataSizeForSort;             // ub循环块大小
    SortRadixMoreCore::unsortedDimNum_ = tilingData_->unsortedDimNumForSort;           // b轴大小
    SortRadixMoreCore::unsortedDimParallel_ = tilingData_->unsortedDimParallelForSort; // b轴使用的核数
    SortRadixMoreCore::lastDimTileNum_ = tilingData_->lastDimTileNumForSort;           // h轴循环次数
    SortRadixMoreCore::sortLoopTimes_ = tilingData_->sortLoopTimesForSort;             // b轴循环次数
    SortRadixMoreCore::lastDimRealCore_ = tilingData_->lastDimNeedCoreForSort;         // h轴需要的核数
    SortRadixMoreCore::tmpUbSize_ = tilingData_->tmpUbSize;                     // 高级api需要用的ub大小

    SortRadixMoreCore::clearCore1_ = tilingData_->keyParams0;     // 用于清零的globalHistGmWk_的核
    SortRadixMoreCore::clearCore0_ = tilingData_->keyParams1;     // 用于清零excusiveBinsGmWk_的核
    SortRadixMoreCore::clearSize_ = tilingData_->keyParams2;      // 每次清零的ub大小，按照大的globalHistGmWk_所需ub算
    SortRadixMoreCore::clearCout_ = tilingData_->keyParams3;      // 清零globalHistGmWk_ ub循环次数
    SortRadixMoreCore::clearCoreSize0_ = tilingData_->keyParams4; // 清零excusiveBinsGmWk_,每个核处理多少个数
    SortRadixMoreCore::clearCoreSize1_ = tilingData_->keyParams5; // 清零globalHistGmWk_，每个核处理多少
}

#endif // SORT_WITH_INDEX_MULTI_BLOCK_H