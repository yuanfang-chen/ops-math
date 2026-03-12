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
    __aicore__ inline SortAndTopKMoreCore(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR value, GM_ADDR sortIndex, GM_ADDR workspace,
        const TopKV2TilingDataSimd* tilingData, TPipe *pipe);
    __aicore__ inline void Process();
private:
    GlobalTensor<T1> sortOutValueGM_;
    GlobalTensor<uint32_t> sortOutIdxGM_;

    TBuf<TPosition::VECCALC> topkResTbuf_;

    const TopKV2TilingDataSimd *tilingData_;

    int64_t topKRealValue_ = 0;
    uint32_t tileDataSize_ = 0;
    uint32_t blockTileNum_ = 0;
    uint32_t tailTileNum_ = 0;

    __aicore__ inline void GetGlobalExcusiveSum(uint32_t round, uint32_t sortLoopRound, GlobalTensor<T1> inputX);
    __aicore__ inline void ProcessRadixSort(GlobalTensor<T1> inputXGm, int64_t gmOffset, uint32_t sortLoopRound);
    __aicore__ inline void ParserTilingData();
    __aicore__ inline void GetValueResData(uint32_t dataCopyLoopTimes, bool hasLastTile, int64_t gmStartOffset,
        uint32_t tileDataSize);
    __aicore__ inline void GetIndexResData(uint32_t dataCopyLoopTimes, bool hasLastTile, int64_t gmStartOffset,
        uint32_t tileDataSize);
    __aicore__ inline void GetTopKRes();
};

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::Init(GM_ADDR x, GM_ADDR value, GM_ADDR sortIndex,
    GM_ADDR workspace, const TopKV2TilingDataSimd* tilingData, TPipe* pipe)
{
    this->blockIdx_ = GetBlockIdx();
    this->pipe_ = pipe;
    tilingData_ = tilingData;
    ParserTilingData();
    this->realCoreNum_ = GetBlockNum();
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        this->factor_ = Sort::CONST_2;
    }

    this->inputXGm_.SetGlobalBuffer((__gm__ T1 *)x);
    this->outValueGm_.SetGlobalBuffer((__gm__ T1 *)value);
    this->outIdxGm_.SetGlobalBuffer((__gm__ T2 *)sortIndex);
    uint64_t wkOffset = this->clearCoreSize0_ * this->clearCore0_;
    uint64_t oneBlockNumB32 = this->oneBlock_ / sizeof(int32_t);
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        wkOffset = wkOffset * Sort::CONST_2;
    }
    wkOffset = CeilDivMul(wkOffset, oneBlockNumB32);
    this->excusiveBinsGmWk_.SetGlobalBuffer((__gm__ uint32_t *)workspace, wkOffset);
    wkOffset = wkOffset * sizeof(uint32_t);

    uint64_t histOffset = this->clearCout_  * this->clearSize_ * this->clearCore1_;
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        histOffset = histOffset * Sort::CONST_2;
    }
    histOffset = CeilDivMul(histOffset, oneBlockNumB32);
    this->globalHistGmWk_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), histOffset);
    wkOffset = wkOffset + histOffset * sizeof(uint32_t);

    uint64_t dbOffset = this->totalDataNum_ * this->unsortedDimParallel_;
    if constexpr (sizeof(T3) == sizeof(int64_t)) {
        dbOffset = dbOffset * Sort::CONST_2;
    }
    dbOffset = CeilDivMul(dbOffset, oneBlockNumB32);
    this->outIdxDbWK_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), dbOffset);
    wkOffset = wkOffset + dbOffset * sizeof(uint32_t);
    sortOutIdxGM_.SetGlobalBuffer((__gm__ uint32_t *)(workspace + wkOffset), dbOffset);
    wkOffset = wkOffset + dbOffset * sizeof(uint32_t);

    uint64_t histTileOffset = this->lastDimTileNum_ * Sort::RADIX_SORT_NUM * this->unsortedDimParallel_;
    this->histTileGmWk_.SetGlobalBuffer((__gm__ uint16_t *)(workspace + wkOffset), histTileOffset);
    wkOffset = wkOffset + histTileOffset * sizeof(uint16_t);
    this->histCumsumTileGmWk_.SetGlobalBuffer((__gm__ uint16_t *)(workspace + wkOffset), histTileOffset);
    wkOffset = wkOffset + histTileOffset * sizeof(uint16_t);

    uint64_t xB8Offset = this->lastDimTileNum_ * this->numTileData_ * this->unsortedDimParallel_;
    xB8Offset = CeilDivMul(xB8Offset, this->oneBlock_);
    this->xB8GmWk_.SetGlobalBuffer((__gm__ uint8_t *)(workspace + wkOffset), xB8Offset);
    wkOffset = wkOffset + xB8Offset * sizeof(uint8_t);

    dbOffset = this->totalDataNum_ * this->unsortedDimParallel_;
    dbOffset = CeilDivMul(dbOffset * sizeof(T1), this->oneBlock_) / sizeof(T1);
    this->outValueDbWK_.SetGlobalBuffer((__gm__ T1 *)(workspace + wkOffset), dbOffset);
    wkOffset = wkOffset + dbOffset * sizeof(T1);
    sortOutValueGM_.SetGlobalBuffer((__gm__ T1 *)(workspace + wkOffset), dbOffset);

    this->pipe_->InitBuffer(this->inQueueX_, 1, this->numTileData_ * sizeof(T1));
    this->pipe_->InitBuffer(this->inQueueIndex_, 1, this->numTileData_ * sizeof(T3));
    this->pipe_->InitBuffer(this->inQueueGlobalHist_, 1, Sort::RADIX_SORT_NUM * sizeof(T3));
    this->pipe_->InitBuffer(this->outValueQueue_, 1, this->numTileData_);
    this->pipe_->InitBuffer(this->blockExcusiveInQue_, 1, Sort::RADIX_SORT_NUM * sizeof(uint16_t));
    this->pipe_->InitBuffer(this->blockHistInQue_, 1, Sort::RADIX_SORT_NUM * sizeof(uint16_t));
    this->pipe_->InitBuffer(this->blockUbFlagQue_, 1, Sort::RADIX_SORT_NUM * sizeof(T3));
    this->pipe_->InitBuffer(this->inputB8Que_, 1, this->numTileData_);
    this->pipe_->InitBuffer(this->outIdxQueue_, 1, this->numTileData_ * sizeof(uint32_t));
    this->pipe_->InitBuffer(this->tmpUb_, this->tmpUbSize_);
    this->pipe_->InitBuffer(this->blockHistFlagUbQue_, 1, Sort::RADIX_SORT_NUM * sizeof(T3));

    this->globalHistGmWkTmp_ = this->globalHistGmWk_.template ReinterpretCast<T3>();
    this->excusiveBinsGmWkTmp_ = this->excusiveBinsGmWk_.template ReinterpretCast<T3>();
}

// template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
// __aicore__ inline uint64_t SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::CeilDivMul(uint64_t a, uint64_t b)
// {
//     return ((a + b - 1) / b) * b;
// }

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::ParserTilingData()
{
    this->totalDataNum_ = tilingData_->lastAxisNum;                // h轴大小
    this->numTileData_ = tilingData_->numTileDataSize;             // ub循环块大小
    this->unsortedDimNum_ = tilingData_->unsortedDimNum;           // b轴大小
    this->unsortedDimParallel_ = tilingData_->unsortedDimParallel; // b轴使用的核数
    this->lastDimTileNum_ = tilingData_->lastDimTileNum;           // h轴循环次数
    this->sortLoopTimes_ = tilingData_->sortLoopTimes;             // b轴循环次数
    this->lastDimRealCore_ = tilingData_->lastDimNeedCore;         // h轴需要的核数
    this->tmpUbSize_ = tilingData_->tmpUbSize;                     // 高级api需要用的ub大小
    topKRealValue_ = tilingData_->topKRealValue;                   // k值
    tileDataSize_ = tilingData_->sortAndTopkTileDataSize;          // 获取topk时tile大小
    blockTileNum_ = tilingData_->sortAndTopkBlockTileNum;          // 获取topk时单核分配tile数量
    tailTileNum_ = tilingData_->sortAndTopkTailTileNum;            // 获取topk时尾部tile数量

    this->clearCore1_ = tilingData_->keyParams0;     // 用于清零的globalHistGmWk_的核
    this->clearCore0_ = tilingData_->keyParams1;     // 用于清零excusiveBinsGmWk_的核
    this->clearSize_ = tilingData_->keyParams2;      // 每次清零的ub大小，按照大的globalHistGmWk_所需ub算
    this->clearCout_ = tilingData_->keyParams3;      // 清零globalHistGmWk_ ub循环次数
    this->clearCoreSize0_ = tilingData_->keyParams4; // 清零excusiveBinsGmWk_,每个核处理多少个数
    this->clearCoreSize1_ = tilingData_->keyParams5; // 清零globalHistGmWk_，每个核处理多少
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::GetValueResData(
    uint32_t dataCopyLoopTimes, bool hasLastTile, int64_t gmStartOffset, uint32_t tileDataSize)
{
    LocalTensor<T1> topkResTensor = topkResTbuf_.Get<T1>();
    for (uint32_t i = 0; i < this->dataCopyLoopTimes; i++) {
        if (hasLastTile &&  i == this->dataCopyLoopTimes - 1) {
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
        DataCopyExtParams dataCopyParam2;
        dataCopyParam2.blockCount = 1;
        dataCopyParam2.blockLen = tileDataSize * sizeof(T1);
        dataCopyParam2.srcStride = 0;
        dataCopyParam2.dstStride = 0;
        DataCopyPad(this->outValueGm_[gmStartOffset], topkResTensor, dataCopyParam2, padParams);
    }
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::GetIndexResData(
    uint32_t dataCopyLoopTimes, bool hasLastTile, int64_t gmStartOffset, uint32_t tileDataSize)
{
    LocalTensor<T1> topkResTensor = topkResTbuf_.Get<T1>();
    GlobalTensor<T2> sortOutIdxTmpGM_ = sortOutIdxGM_.template ReinterpretCast<T2>();
    for (uint32_t i = 0; i < this->dataCopyLoopTimes; i++) {
        if (hasLastTile &&  i == this->dataCopyLoopTimes - 1) {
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
        DataCopyExtParams dataCopyParam2;
        dataCopyParam2.blockCount = 1;
        dataCopyParam2.blockLen = tileDataSize * sizeof(T2);
        dataCopyParam2.srcStride = 0;
        dataCopyParam2.dstStride = 0;
        DataCopyPad(outIdxGm_[gmStartOffset], topkResTensor, dataCopyParam2, padParams);
    }
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::GetTopKRes()
{
    // 重置TPipe
    this->pipe_.Reset();
    // dataCopyBufferSize_为UB最大的可用空间大小
    uint32_t maxDTypeSize = sizeof(T1) >= sizeof(T2) ? sizeof(T1) : sizeof(T2);
    this->pipe_.InitBuffer(topkResTbuf_, maxDTypeSize * tileDataSize_);

    uint32_t dataCopyLoopTimes =
        (tailTileNum_ > 0 && this->blockIdx_ < tailTileNum_) ? blockTileNum_ + 1 : blockTileNum_;
    bool hasLastTile = false;
    if (blockTileNum_ > 0 && this->blockIdx_ == this->realCoreNum_ - 1) {
        hasLastTile = true;
    } else if (blockTileNum_ == 0 && this->blockIdx_ == tailTileNum_ - 1) {
        hasLastTile = true;
    }
    int64_t gmStartOffset = 0;
    if (this->blockIdx_ < tailTileNum_) {
        gmStartOffset = (blockTileNum_ + 1) * this->blockIdx_;
    } else {
        gmStartOffset = (blockTileNum_ + 1) * tailTileNum_ + (this->blockIdx_ - tailTileNum_) * blockTileNum_;
    }
    // 超大shape场景下，unsortedDimParallel_ = 1
    for (uint32_t i = 0; i < this->unsortedDimParallel_; i++) {
        uint32_t tileDataSize = tileDataSize_;
        GetValueResData(dataCopyLoopTimes, hasLastTile, gmStartOffset, tileDataSize);
        GetIndexResData(dataCopyLoopTimes, hasLastTile, gmStartOffset, tileDataSize);
    }
} 

/*
template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::GetGlobalExcusiveSum(uint32_t round,
    uint32_t sortLoopRound, GlobalTensor<T1> inputX)
{
    uint32_t startTileId = this->blockIdx_ % this->lastDimRealCore_;
    uint32_t unSortId = this->blockIdx_ / this->lastDimRealCore_;
    uint32_t unsortedDimIndex = unSortId + sortLoopRound * this->unsortedDimParallel_;
    int64_t xUnsortOffset = unSortId * this->totalDataNum_;
    if (unsortedDimIndex < this->unsortedDimNum_) {
        LocalTensor<uint32_t> blockExcusiveUb = this->blockUbFlagQue_.template AllocTensor<uint32_t>();

        uint32_t excusiveBinOffset = unSortId * Sort::RADIX_SORT_NUM * sizeof(T1) + round * Sort::RADIX_SORT_NUM;
        if constexpr (sizeof(T3) == sizeof(uint32_t)) {
            Duplicate(blockExcusiveUb, static_cast<uint32_t>(0), Sort::RADIX_SORT_NUM);
        } else {
            Duplicate(blockExcusiveUb, static_cast<uint32_t>(0), Sort::RADIX_SORT_NUM * Sort::CONST_2);
        }
        for (uint32_t tileId = startTileId; tileId < this->lastDimTileNum_; tileId += this->lastDimRealCore_) {
            uint64_t tileOffset = tileId * this->numTileData_;    // 可能超过INT64最大值，用uint64
            uint64_t remainTileDataNum = this->totalDataNum_ - tileOffset;
            if (this->totalDataNum_ < tileOffset) {
                break;
            }
            uint32_t currTileSize = SortGetMin<uint32_t>(remainTileDataNum, this->numTileData_);
            // copy gm to ub
            LocalTensor<T1> xLocal = this->inQueueX_.template AllocTensor<T1>();

            if (round == 0) {
                Sort::CopyDataIn<T1>(inputX[xUnsortOffset], xLocal, tileOffset, currTileSize);
            } else {
                Sort::CopyDataIn<T1>(this->inputXDbGm_.Current()[xUnsortOffset], xLocal, tileOffset, currTileSize);
            }
            this->inQueueX_.template EnQue(xLocal);
            xLocal = this->inQueueX_.template DeQue<T1>();
            // convert singed data to unsinged
            LocalTensor<UT> xUbCopy = this->PreProcess(xLocal, currTileSize);
            LocalTensor<uint8_t> inputB8Ub = this->inputB8Que_.template AllocTensor<uint8_t>();
            LocalTensor<uint16_t> histUb = this->outIdxQueue_.template AllocTensor<uint16_t>();
            LocalTensor<uint16_t> histCumsumUb = this->outValueQueue_.template AllocTensor<uint16_t>();
            LocalTensor<T3> blockExcusiveUbTmp = blockExcusiveUb.template ReinterpretCast<T3>();
            this->PreGlobalExcusiveSum(xUbCopy, blockExcusiveUbTmp, histUb, histCumsumUb, inputB8Ub, currTileSize, round,
                tileId);
            this->inQueueX_.FreeTensor(xLocal);
            this->inputB8Que_.template EnQue<QuePosition::VECCALC, QuePosition::VECOUT>(inputB8Ub);
            inputB8Ub = this->inputB8Que_.template DeQue<QuePosition::VECCALC, QuePosition::VECOUT, uint8_t>();
            this->copyParams.blockCount = 1;
            this->copyParams.blockLen = currTileSize * sizeof(uint8_t);
            this->copyParams.srcStride = 0;
            this->copyParams.dstStride = 0;
            DataCopyPad(this->xB8GmWk_[xUnsortOffset + tileOffset], inputB8Ub, this->copyParams);
            this->inputB8Que_.template FreeTensor(inputB8Ub);

            this->outIdxQueue_.template EnQue(histUb);
            histUb = this->outIdxQueue_.template DeQue<uint16_t>();
            this->copyParams.blockCount = 1;
            this->copyParams.blockLen = Sort::RADIX_SORT_NUM * sizeof(uint16_t);
            this->copyParams.srcStride = 0;
            this->copyParams.dstStride = 0;
            DataCopyPad(this->histTileGmWk_[unSortId * Sort::RADIX_SORT_NUM * this->lastDimTileNum_ + tileId * Sort::RADIX_SORT_NUM], histUb,
                this->copyParams);
            this->outIdxQueue_.template FreeTensor(histUb);

            this->outValueQueue_.template EnQue(histCumsumUb);
            histCumsumUb = this->outValueQueue_.template DeQue<uint16_t>();
            DataCopyPad(this->histCumsumTileGmWk_[unSortId * Sort::RADIX_SORT_NUM * this->lastDimTileNum_ + tileId * Sort::RADIX_SORT_NUM],
                histCumsumUb, this->copyParams);
            this->outValueQueue_.FreeTensor(histCumsumUb);
        }
        this->blockUbFlagQue_.template EnQue(blockExcusiveUb);
        blockExcusiveUb = this->blockUbFlagQue_.template DeQue<uint32_t>();
        if constexpr (sizeof(T3) == sizeof(uint32_t)) {
            this->copyParams.blockCount = 1;
            this->copyParams.blockLen = Sort::RADIX_SORT_NUM * sizeof(uint32_t);
            this->copyParams.srcStride = 0;
            this->copyParams.dstStride = 0;

            SetAtomicAdd<int32_t>();
            DataCopyPad(this->excusiveBinsGmWk_[excusiveBinOffset], blockExcusiveUb, this->copyParams);
            SetAtomicNone();
        } else {
            // 超过int32表示范围，计算globaloffset时int32已经不够了，所以用simt的int64的atomicadd
            Simt::VF_CALL<Sort::SimtGlobalOffset<T3>>(Simt::Dim3(Sort::RADIX_SORT_NUM), excusiveBinOffset,
                (__gm__ T3 *)(this->excusiveBinsGmWk_.GetPhyAddr()), (__ubuf__ T3 *)(blockExcusiveUb.GetPhyAddr()), (__gm__ T3 *)(sortOutIdxGM_.GetPhyAddr()));
        }
        this->blockUbFlagQue_.template FreeTensor(blockExcusiveUb);
    }
}
*/

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::ProcessRadixSort(GlobalTensor<T1> inputXGm,
    int64_t gmOffset, uint32_t sortLoopRound)
{
    this->ClearWorkSapce();
    SyncAll();

    if constexpr (sizeof(T2) == sizeof(uint32_t)) {
        if constexpr (sizeof(T1) == sizeof(int8_t)) {
            this->inputXDbGm_.SetDoubleBuffer(this->outValueDbWK_, sortOutValueGM_);
            this->idxDbGm_.SetDoubleBuffer(this->outIdxDbWK_, sortOutIdxGM_);
        } else {
            this->inputXDbGm_.SetDoubleBuffer(sortOutValueGM_, this->outValueDbWK_);
            this->idxDbGm_.SetDoubleBuffer(sortOutIdxGM_, this->outIdxDbWK_);
        }
    } else {
        if constexpr (sizeof(T1) == sizeof(int8_t)) {
            this->inputXDbGm_.SetDoubleBuffer(this->outValueDbWK_, sortOutValueGM_);
            this->idxDbGm_.SetDoubleBuffer(this->outIdxDbWK_, sortOutIdxGM_);
        } else {
            this->inputXDbGm_.SetDoubleBuffer(sortOutValueGM_, this->outValueDbWK_);
            this->idxDbGm_.SetDoubleBuffer(sortOutIdxGM_, this->outIdxDbWK_);
        }
    }
    for (uint32_t round = 0; round < static_cast<uint32_t>(sizeof(T1)); round++) {
        this->GetGlobalExcusiveSum(round, sortLoopRound, inputXGm);
        SyncAll();
        this->ComputeOnePass(round, sortLoopRound, inputXGm);
        SyncAll();
    }
    GetTopKRes();
}

template <typename T1, typename T2, typename UT, typename T3, uint64_t isDescend>
__aicore__ inline void SortAndTopKMoreCore<T1, T2, UT, T3, isDescend>::Process()
{
    if (this->blockIdx_ > this->realCoreNum_) {
        return;
    }
    for (uint32_t i = 0; i < this->sortLoopTimes_; i++) {
        int64_t loopOffset = i * this->unsortedDimParallel_ * this->totalDataNum_;
        ProcessRadixSort(this->inputXGm_[loopOffset], loopOffset, i);
    }
}

} // namespace SortAndTopK

#endif // SORT_AND_TOP_K_MORE_CORE_H