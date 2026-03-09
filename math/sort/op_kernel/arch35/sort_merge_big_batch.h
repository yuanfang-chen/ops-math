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
 * \file sort_merge_big_batch.h
 * \brief Sort Merge for big batch scenario (B > maxCoreNum, N > 4096, fp32)
 * \details This template handles the case where:
 *          1. Data type is fp32
 *          2. Batch dimension (B) > maxCoreNum
 *          3. Sort axis (N) > 4096
 *          Uses AscendC::Sort for UB sorting and MrgSort for merging.
 */

#ifndef SORT_MERGE_BIG_BATCH_H
#define SORT_MERGE_BIG_BATCH_H

#include <cmath>
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "kernel_tiling/kernel_tiling.h"

namespace Sort {
using namespace AscendC;

constexpr uint32_t DEALING_CONCAT_NUM_ONCE = 16;
constexpr uint32_t DEALING_SORT_NUM_ONCE = 32;
constexpr uint32_t DEALING_EXTRACT_NUM_ONCE = 32;
constexpr uint32_t MERGE_LIST_MAX_NUM = 2;  // Two-way merge (conservative approach)
constexpr uint32_t BLOCK_UB = Ops::Base::GetUbBlockSize();
constexpr uint32_t DOUBLE_BUFFER = 2;
constexpr uint32_t MAX_BLOCKS_PER_ROW = 64;  // Maximum blocks per row for merge tracking

/**
 * @brief SortMergeBigBatch class for handling large batch sort with merge
 * @tparam ValueType Input data type (float)
 * @tparam IndexType Index data type (int32_t or int64_t)
 * @tparam isDescend Sort order: true for descending, false for ascending
 */
template <typename ValueType, typename IndexType, bool isDescend>
class SortMergeBigBatch {
public:
    __aicore__ inline SortMergeBigBatch() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR value, GM_ADDR indices, GM_ADDR workspace,
        const SortRegBaseTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // Main processing functions
    __aicore__ inline void ProcessSingleBatch(int64_t batchIdx);
    __aicore__ inline void SortSingleBatchInUb(GlobalTensor<ValueType> inputX, int64_t batchOffset);
    __aicore__ inline uint32_t MergeSingleBatch(int64_t batchIdx);  // Returns final result region (0=Ping, 1=Pong)
    __aicore__ inline void ExtractAndCopyOut(int64_t batchIdx, uint32_t resultRegion);  // resultRegion: 0=Ping, 1=Pong
    
    // Helper functions
    __aicore__ inline void CopyInBlock(GlobalTensor<ValueType> inputX, LocalTensor<ValueType> xLocal, 
        uint32_t blockId, uint32_t actualElem);
    __aicore__ inline void SortBlockToStruct(LocalTensor<ValueType> xLocal, LocalTensor<ValueType> sortedLocal,
        uint32_t actualElem, uint32_t baseOffset);
    __aicore__ inline void CopyOutToCache(LocalTensor<ValueType> sortedLocal, 
        int64_t batchIdx, uint32_t blockId, uint32_t actualElem);
    __aicore__ inline void InitIndexLocal(LocalTensor<uint32_t> indexLocal, uint32_t baseOffset, uint32_t actualElem);
    
    // Merge helper functions
    __aicore__ inline void LoadBlockToUb(LocalTensor<ValueType> cacheLocal, int64_t batchIdx, 
        uint32_t blockId, uint32_t elemCount, uint32_t blockElemCount);
    __aicore__ inline void LoadBlockToUbByOffset(LocalTensor<ValueType> cacheLocal, int64_t cacheOffset,
        uint32_t elemCount);
    // Incremental merge helper - uses partial merge (MrgSort with true) in a loop
    __aicore__ inline void DoIncrementalMerge(int64_t srcRegionOffset, int64_t cacheBatchOffset,
        uint32_t srcOffset0, uint32_t srcOffset1, int64_t dstOffsetBase,
        uint32_t totalElem0, uint32_t totalElem1);
    
    // Data members
    TPipe* pipe_;
    const SortRegBaseTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    
    // GM buffers
    GlobalTensor<ValueType> inputXGm_;
    GlobalTensor<ValueType> outValueGm_;
    GlobalTensor<IndexType> outIdxGm_;
    GlobalTensor<ValueType> cacheGm_;  // TMP_CACHE for intermediate sorted data (sort struct = 8 bytes)
    
    // Tiling parameters
    int64_t batchNum_ = 0;           // Total batch number (B)
    int64_t sortAxisNum_ = 0;        // Sort axis length (N)
    uint32_t blockFactor_ = 0;       // Batch per core
    uint32_t ubFactor_ = 0;          // UB block size for Phase1/Phase2
    uint32_t extractChunkSize_ = 0;  // UB chunk size for Phase3 extract
    uint32_t blocksPerRow_ = 0;      // Number of blocks per row
    uint32_t maxCoreNum_ = 0;        // Maximum core number
    uint32_t alignNum_ = 0;          // Aligned N for cache allocation
    
    // Queues and buffers for UB sorting
    TQue<QuePosition::VECIN, 1> inQueueX_;  // Single buffer is sufficient
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outValueQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outIdxQueue_;      // For Extract output (uint32_t)
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outIdxInt64Queue_; // For int64 index output (only used when IndexType=int64_t)
    
    // Temp buffers for Sort API
    TBuf<TPosition::VECCALC> concatTmpBuf_;
    TBuf<TPosition::VECCALC> sortTmpBuf_;
    TBuf<TPosition::VECCALC> sortedLocalTbuf_;    // Sort API output (sort struct format, 8 bytes/element)
    TBuf<TPosition::VECCALC> indexTmpBuf_;

    // Merge queues - two separate input queues for two-way merge, each single buffer
    TQue<QuePosition::VECIN, 1> mergeInQueue0_;
    TQue<QuePosition::VECIN, 1> mergeInQueue1_;
    TQue<QuePosition::VECOUT, 1> mergeOutQueue_;
    
    // Phase 3 queue - independent from Phase 2, can use DOUBLE_BUFFER for pipelining
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> extractInQueue_;
};

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::Init(GM_ADDR x, GM_ADDR value, GM_ADDR indices,
    GM_ADDR workspace, const SortRegBaseTilingData* tilingData, TPipe* pipe)
{
    blockIdx_ = GetBlockIdx();
    pipe_ = pipe;
    tilingData_ = tilingData;
    
    // Parse tiling data
    batchNum_ = tilingData_->unsortedDimNum;        // B
    sortAxisNum_ = tilingData_->lastAxisNum;        // N
    blockFactor_ = tilingData_->keyParams0;         // Batch per core
    ubFactor_ = tilingData_->numTileDataSize;       // UB block size for Phase1/Phase2
    extractChunkSize_ = tilingData_->keyParams4;    // Extract chunk size for Phase3
    blocksPerRow_ = tilingData_->lastDimTileNum;    // Blocks per row
    maxCoreNum_ = tilingData_->lastDimNeedCore;     // Max core number used
    alignNum_ = tilingData_->keyParams3;            // Aligned N

    // Set GM buffers
    inputXGm_.SetGlobalBuffer((__gm__ ValueType*)x);
    outValueGm_.SetGlobalBuffer((__gm__ ValueType*)value);
    outIdxGm_.SetGlobalBuffer((__gm__ IndexType*)indices);
    
    // Cache stores sort struct data (8 bytes per element: index + value)
    // Each core has its own cache region
    // Calculate per-core workspace offset to avoid conflicts in multi-core scenario
    // perBatchCacheLen: 32B-aligned sort struct length for one batch (with ping-pong, in ValueType units)
    uint32_t perBatchCacheLen = AscendC::GetSortLen<ValueType>(alignNum_) * 2;  // ping-pong
    uint32_t perCoreCacheLen = perBatchCacheLen * blockFactor_;

    cacheGm_.SetGlobalBuffer((__gm__ ValueType*)workspace + blockIdx_ * perCoreCacheLen);

    // Note: Queue/Buffer initialization is deferred to Process() per phase
    // to optimize UB usage. Each phase initializes only what it needs.
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::Process()
{
    // Calculate batch range for this core
    int64_t startBatch = blockIdx_ * blockFactor_;
    int64_t endBatch = (startBatch + blockFactor_ < batchNum_) ?
                       (startBatch + blockFactor_) : batchNum_;

    if (startBatch >= batchNum_) {
        return;  // This core has no work
    }

    // GetSortLen returns sort struct element count (value+index interleaved, 2x actual elements)
    uint32_t sortBufferSize = AscendC::GetSortLen<ValueType>(ubFactor_) * sizeof(ValueType);

    // ========== Phase 1: Sort each batch in UB ==========
    // Buffers: inQueueX_(4B/elem), concat/sort/sorted(8B/elem, sort struct), index(4B/elem)
    uint32_t sortStructBufferSize = AscendC::GetSortLen<ValueType>(ubFactor_) * sizeof(ValueType);

    pipe_->InitBuffer(inQueueX_, 1, ubFactor_ * sizeof(ValueType));
    pipe_->InitBuffer(concatTmpBuf_, sortBufferSize);
    pipe_->InitBuffer(sortTmpBuf_, sortBufferSize);
    pipe_->InitBuffer(sortedLocalTbuf_, sortStructBufferSize);
    pipe_->InitBuffer(indexTmpBuf_, ubFactor_ * sizeof(uint32_t));

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        SortSingleBatchInUb(inputXGm_, batchIdx * sortAxisNum_);
    }

    // Release Phase 1 UB resources
    pipe_->Reset();

    // ========== Phase 2: Merge sorted blocks ==========
    uint32_t mergeInBlockSize = AscendC::GetSortLen<ValueType>(ubFactor_) * sizeof(ValueType);
    uint32_t mergeOutBlockSize = AscendC::GetSortLen<ValueType>(2 * ubFactor_) * sizeof(ValueType);

    pipe_->InitBuffer(mergeInQueue0_, 1, mergeInBlockSize);
    pipe_->InitBuffer(mergeInQueue1_, 1, mergeInBlockSize);
    pipe_->InitBuffer(mergeOutQueue_, 1, mergeOutBlockSize);

    uint32_t resultRegion = 0;
    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        resultRegion = MergeSingleBatch(batchIdx);
    }

    // Release Phase 2 UB resources
    pipe_->Reset();

    // ========== Phase 3: Extract and copy output ==========
    uint32_t extractInSize = AscendC::GetSortLen<ValueType>(extractChunkSize_) * sizeof(ValueType);

    pipe_->InitBuffer(extractInQueue_, DOUBLE_BUFFER, extractInSize);
    pipe_->InitBuffer(outValueQueue_, DOUBLE_BUFFER, extractChunkSize_ * sizeof(ValueType));
    pipe_->InitBuffer(outIdxQueue_, DOUBLE_BUFFER, extractChunkSize_ * sizeof(uint32_t));
    if constexpr (IsSameType<int64_t, IndexType>::value) {
        pipe_->InitBuffer(outIdxInt64Queue_, DOUBLE_BUFFER, extractChunkSize_ * sizeof(int64_t));
    }

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        ExtractAndCopyOut(batchIdx, resultRegion);
    }
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::SortSingleBatchInUb(
    GlobalTensor<ValueType> inputX, int64_t batchOffset)
{
    for (uint32_t blockId = 0; blockId < blocksPerRow_; blockId++) {
        int64_t elemOffset = blockId * ubFactor_;
        uint32_t actualElem = (elemOffset + ubFactor_ <= sortAxisNum_) ?
                              ubFactor_ : (sortAxisNum_ - elemOffset);

        LocalTensor<ValueType> xLocal = inQueueX_.AllocTensor<ValueType>();
        CopyInBlock(inputX[batchOffset], xLocal, blockId, actualElem);
        inQueueX_.EnQue(xLocal);

        // Sort output: sort struct format (value+index, 8B/elem) for MrgSort compatibility
        xLocal = inQueueX_.DeQue<ValueType>();

        // baseOffset: global index within batch for correct index generation
        uint32_t baseOffset = blockId * ubFactor_;
        LocalTensor<ValueType> sortedLocal = sortedLocalTbuf_.Get<ValueType>();
        SortBlockToStruct(xLocal, sortedLocal, actualElem, baseOffset);

        inQueueX_.FreeTensor(xLocal);

        // Copy sort struct (8B/elem) to ping-pong cache
        CopyOutToCache(sortedLocal, batchOffset / sortAxisNum_, blockId, actualElem);
    }
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::CopyInBlock(
    GlobalTensor<ValueType> inputX, LocalTensor<ValueType> xLocal, uint32_t blockId, uint32_t actualElem)
{
    uint32_t alignSize = (actualElem + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    
    // Copy actual data with padding
    uint32_t currTileSizeAlign = Align(actualElem, sizeof(ValueType));
    
    ValueType defaultValue = isDescend ? static_cast<ValueType>(-INFINITY) : static_cast<ValueType>(NAN);
    DataCopyPadExtParams<ValueType> padParams;
    padParams.isPad = true;
    padParams.rightPadding = currTileSizeAlign - actualElem;
    padParams.paddingValue = defaultValue;
    
    DataCopyExtParams dataCopyParam;
    dataCopyParam.blockCount = 1;
    dataCopyParam.blockLen = actualElem * sizeof(ValueType);
    dataCopyParam.srcStride = 0;
    dataCopyParam.dstStride = 0;
    
    DataCopyPad(xLocal, inputX[blockId * ubFactor_], dataCopyParam, padParams);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::InitIndexLocal(
    LocalTensor<uint32_t> indexLocal, uint32_t baseOffset, uint32_t actualElem)
{
    // Initialize index: baseOffset, baseOffset+1, ..., baseOffset+actualElem-1
    LocalTensor<int32_t> tempIndexLocal = indexLocal.template ReinterpretCast<int32_t>();
    ArithProgression<int32_t>(tempIndexLocal, baseOffset, 1, actualElem);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::SortBlockToStruct(
    LocalTensor<ValueType> xLocal, LocalTensor<ValueType> sortedLocal,
    uint32_t actualElem, uint32_t baseOffset)
{
    uint32_t alignSize = (actualElem + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    uint32_t sortRepeatTimes = (alignSize + DEALING_SORT_NUM_ONCE - 1) / DEALING_SORT_NUM_ONCE;
    uint32_t concatRepeatTimes = (alignSize + DEALING_CONCAT_NUM_ONCE - 1) / DEALING_CONCAT_NUM_ONCE;

    // Get temp buffers
    LocalTensor<ValueType> concatTmpLocal = concatTmpBuf_.Get<ValueType>();
    LocalTensor<ValueType> sortTmpLocal = sortTmpBuf_.Get<ValueType>();
    LocalTensor<uint32_t> indexTmpLocal = indexTmpBuf_.Get<uint32_t>();

    InitIndexLocal(indexTmpLocal, baseOffset, actualElem);

    // Flip sign bit for ascending order (Sort API sorts ascending by default)
    if constexpr (!isDescend) {
        LocalTensor<int32_t> castTensor = xLocal.template ReinterpretCast<int32_t>();
        const int32_t XOR_OP_VALUE_FP = 0x80000000;
        Adds(castTensor, castTensor, XOR_OP_VALUE_FP, alignSize);
    }

    // Concat -> Sort
    LocalTensor<ValueType> concatLocal;
    Concat(concatLocal, xLocal, concatTmpLocal, concatRepeatTimes);

    AscendC::Sort<ValueType, true>(sortedLocal, concatLocal, indexTmpLocal, sortTmpLocal, sortRepeatTimes);

    // Note: Keep sign-flipped data for merge, flip back only in ExtractAndCopyOut
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::CopyOutToCache(
    LocalTensor<ValueType> sortedLocal,
    int64_t batchIdx, uint32_t blockId, uint32_t actualElem)
{
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);
    uint32_t blockSortLen = AscendC::GetSortLen<ValueType>(ubFactor_);

    // Cache layout: [batch0 ping][batch0 pong][batch1 ping][batch1 pong]... (*2 for ping-pong)
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * blockSortLen;
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;

    // Wait for Sort completion (V pipe -> MTE3)
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);

    uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(actualElem) * sizeof(ValueType);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyBlockLen;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    DataCopyPad(cacheGm_[cacheOffset], sortedLocal, copyParams);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline uint32_t SortMergeBigBatch<ValueType, IndexType, isDescend>::MergeSingleBatch(int64_t batchIdx)
{
    uint32_t numBlocks = blocksPerRow_;
    uint32_t srcBlockElemCount = ubFactor_;

    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);
    uint32_t blockSortLen = AscendC::GetSortLen<ValueType>(srcBlockElemCount);
    

    // Track block offsets: needed for variable block sizes (esp. last block) across merge rounds
    uint32_t blockOffsets[MAX_BLOCKS_PER_ROW];  // Offset in ValueType units
    uint32_t blockSizes[MAX_BLOCKS_PER_ROW];    // Actual element count per block

    // Initialize block offsets and sizes
    for (uint32_t i = 0; i < numBlocks; i++) {
        blockOffsets[i] = i * blockSortLen;
        if (i < numBlocks - 1) {
            blockSizes[i] = srcBlockElemCount;
        } else {
            // Last block may be smaller
            blockSizes[i] = (sortAxisNum_ > i * srcBlockElemCount) ?
                           (sortAxisNum_ - i * srcBlockElemCount) : 0;
        }
    }

    // Ping-pong: alternate between two cache regions (Ping=offset 0, Pong=offset batchSortLen)
    uint32_t pingPongFlag = 0;
    uint32_t mergeRounds = 0;

    while (numBlocks > 1) {
        uint32_t newNumBlocks = 0;
        uint32_t newBlockOffsets[MAX_BLOCKS_PER_ROW];
        uint32_t newBlockSizes[MAX_BLOCKS_PER_ROW];
        uint32_t cumulativeOffset = 0;

        for (uint32_t i = 0; i < numBlocks; i += 2) {
            if (i + 1 < numBlocks) {
                uint32_t elemCount0 = blockSizes[i];
                uint32_t elemCount1 = blockSizes[i + 1];

                int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                uint32_t srcOffset0 = blockOffsets[i];
                uint32_t srcOffset1 = blockOffsets[i + 1];
                int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                int64_t dstOffsetBase = cacheBatchOffset + dstRegionOffset;

                // Unified incremental merge for all block sizes
                DoIncrementalMerge(srcRegionOffset, cacheBatchOffset, srcOffset0, srcOffset1,
                                  dstOffsetBase + cumulativeOffset,
                                  elemCount0, elemCount1);

                // Record new block info
                newBlockOffsets[newNumBlocks] = cumulativeOffset;
                newBlockSizes[newNumBlocks] = elemCount0 + elemCount1;
                cumulativeOffset += AscendC::GetSortLen<ValueType>(elemCount0 + elemCount1);
                newNumBlocks++;
                
            } else {
                // Odd block, copy to destination (handle large blocks with chunking)
                uint32_t elemCount = blockSizes[i];
                
                if (elemCount > 0) {
                    // Calculate source/destination base offsets
                    int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                    int64_t srcBaseOffset = cacheBatchOffset + srcRegionOffset + blockOffsets[i];
                    int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                    int64_t dstBaseOffset = cacheBatchOffset + dstRegionOffset + cumulativeOffset;

                    uint32_t remainElems = elemCount;
                    uint32_t srcChunkOffset = 0;
                    uint32_t dstChunkOffset = 0;

                    while (remainElems > 0) {
                        uint32_t chunkSize = (remainElems > ubFactor_) ? ubFactor_ : remainElems;
                        int64_t srcAddr = srcBaseOffset + AscendC::GetSortLen<ValueType>(srcChunkOffset);
                        int64_t dstAddr = dstBaseOffset + AscendC::GetSortLen<ValueType>(dstChunkOffset);
                        
                        LocalTensor<ValueType> tempLocal = mergeInQueue0_.AllocTensor<ValueType>();
                        LoadBlockToUbByOffset(tempLocal, srcAddr, chunkSize);
                        // PIPE_ALL required: same UB buffer accessed by both MTE2 (Load) and MTE3 (Copy)
                        // Must wait for both engines to complete before next iteration reuses tempLocal
                        PipeBarrier<PIPE_ALL>();

                        DataCopyExtParams copyParams;
                        copyParams.blockCount = 1;
                        copyParams.blockLen = AscendC::GetSortLen<ValueType>(chunkSize) * sizeof(ValueType);
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPad(cacheGm_[dstAddr], tempLocal, copyParams);
                        // PIPE_ALL required: ensure MTE3 completes before tempLocal is freed and reused
                        PipeBarrier<PIPE_ALL>();
                        
                        mergeInQueue0_.FreeTensor(tempLocal);
                        
                        remainElems -= chunkSize;
                        srcChunkOffset += chunkSize;
                        dstChunkOffset += chunkSize;
                    }

                    newBlockOffsets[newNumBlocks] = cumulativeOffset;
                    newBlockSizes[newNumBlocks] = elemCount;
                    cumulativeOffset += AscendC::GetSortLen<ValueType>(elemCount);
                    newNumBlocks++;
                }
            }
        }

        for (uint32_t i = 0; i < newNumBlocks; i++) {
            blockOffsets[i] = newBlockOffsets[i];
            blockSizes[i] = newBlockSizes[i];
        }
        numBlocks = newNumBlocks;
        pingPongFlag = 1 - pingPongFlag;
        mergeRounds++;
    }

    return (mergeRounds == 0) ? 0 : pingPongFlag;
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::LoadBlockToUb(
    LocalTensor<ValueType> cacheLocal, int64_t batchIdx, uint32_t blockId, uint32_t elemCount, uint32_t blockElemCount)
{
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);

    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * AscendC::GetSortLen<ValueType>(blockElemCount);
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = AscendC::GetSortLen<ValueType>(elemCount) * sizeof(ValueType);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};

    DataCopyPad(cacheLocal, cacheGm_[cacheOffset], copyParams, padParams);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::LoadBlockToUbByOffset(
    LocalTensor<ValueType> cacheLocal, int64_t cacheOffset, uint32_t elemCount)
{
    uint32_t blockLen = AscendC::GetSortLen<ValueType>(elemCount) * sizeof(ValueType);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = blockLen;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};

    DataCopyPad(cacheLocal, cacheGm_[cacheOffset], copyParams, padParams);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::DoIncrementalMerge(
    int64_t srcRegionOffset, int64_t cacheBatchOffset,
    uint32_t srcOffset0, uint32_t srcOffset1, int64_t dstOffsetBase,
    uint32_t totalElem0, uint32_t totalElem1)
{
    uint32_t remain0 = totalElem0;
    uint32_t remain1 = totalElem1;
    uint32_t gmOffset0 = 0;
    uint32_t gmOffset1 = 0;
    uint32_t dstCumulativeOffset = 0;
    const uint32_t maxPerList = ubFactor_;

    LocalTensor<ValueType> dstLocal = mergeOutQueue_.AllocTensor<ValueType>();

    uint32_t iteration = 0;
    while (remain0 > 0 && remain1 > 0) {
        LocalTensor<ValueType> src0Local = mergeInQueue0_.AllocTensor<ValueType>();
        LocalTensor<ValueType> src1Local = mergeInQueue1_.AllocTensor<ValueType>();
        uint32_t loadCount0 = (remain0 > maxPerList) ? maxPerList : remain0;
        uint32_t loadCount1 = (remain1 > maxPerList) ? maxPerList : remain1;
        
        int64_t src0Addr = cacheBatchOffset + srcRegionOffset + srcOffset0 + gmOffset0;
        int64_t src1Addr = cacheBatchOffset + srcRegionOffset + srcOffset1 + gmOffset1;

        LoadBlockToUbByOffset(src0Local, src0Addr, loadCount0);
        LoadBlockToUbByOffset(src1Local, src1Addr, loadCount1);

        // PIPE_ALL required: src buffers accessed by MTE2 (Load) and will be read by V (MrgSort)
        // dstLocal from previous iteration was written by MTE3, may overlap with current src
        // Must ensure all DMA engines complete before MrgSort reads src and writes dst
        PipeBarrier<PIPE_ALL>();

        // Prepare MrgSort parameters
        uint16_t elementCountList[4] = {
            static_cast<uint16_t>(loadCount0),
            static_cast<uint16_t>(loadCount1),
            0, 0
        };
        uint32_t listSortedNums[4] = {0, 0, 0, 0};
        uint16_t validBit = 0b0011;  // Both lists valid
        

        MrgSortSrcList sortList(src0Local, src1Local, src0Local, src0Local);

        MrgSort<ValueType, true>(dstLocal, sortList, elementCountList, listSortedNums, validBit, 1);
        PipeBarrier<PIPE_V>();

        uint32_t mergedCount = listSortedNums[0] + listSortedNums[1];
        int64_t dstAddr = dstOffsetBase + dstCumulativeOffset;
        uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(mergedCount) * sizeof(ValueType);

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyBlockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstAddr], dstLocal, copyParams);
        PipeBarrier<PIPE_MTE3>();

        uint32_t sortLen0 = AscendC::GetSortLen<ValueType>(listSortedNums[0]);
        uint32_t sortLen1 = AscendC::GetSortLen<ValueType>(listSortedNums[1]);
        uint32_t sortLenMerged = AscendC::GetSortLen<ValueType>(mergedCount);

        gmOffset0 += sortLen0;
        gmOffset1 += sortLen1;
        remain0 -= listSortedNums[0];
        remain1 -= listSortedNums[1];
        dstCumulativeOffset += sortLenMerged;

        mergeInQueue0_.FreeTensor(src0Local);
        mergeInQueue1_.FreeTensor(src1Local);
        iteration++;
    }

    while (remain0 > 0) {
        uint32_t loadCount = (remain0 > maxPerList) ? maxPerList : remain0;
        int64_t srcAddr = cacheBatchOffset + srcRegionOffset + srcOffset0 + gmOffset0;
        int64_t dstAddr = dstOffsetBase + dstCumulativeOffset;

        LocalTensor<ValueType> srcLocal = mergeInQueue0_.AllocTensor<ValueType>();
        LoadBlockToUbByOffset(srcLocal, srcAddr, loadCount);
        // PIPE_ALL required: srcLocal accessed by both MTE2 (Load) and MTE3 (Copy) in same iteration
        // Loop reuses same queue buffer, must ensure no overlap between consecutive iterations
        PipeBarrier<PIPE_ALL>();

        uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(loadCount) * sizeof(ValueType);

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyBlockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstAddr], srcLocal, copyParams);
        PipeBarrier<PIPE_MTE3>();

        gmOffset0 += AscendC::GetSortLen<ValueType>(loadCount);
        remain0 -= loadCount;
        dstCumulativeOffset += AscendC::GetSortLen<ValueType>(loadCount);

        mergeInQueue0_.FreeTensor(srcLocal);
    }

    while (remain1 > 0) {
        uint32_t loadCount = (remain1 > maxPerList) ? maxPerList : remain1;
        int64_t srcAddr = cacheBatchOffset + srcRegionOffset + srcOffset1 + gmOffset1;
        int64_t dstAddr = dstOffsetBase + dstCumulativeOffset;

        LocalTensor<ValueType> srcLocal = mergeInQueue1_.AllocTensor<ValueType>();
        LoadBlockToUbByOffset(srcLocal, srcAddr, loadCount);
        // PIPE_ALL required: srcLocal accessed by both MTE2 (Load) and MTE3 (Copy) in same iteration
        // Loop reuses same queue buffer, must ensure no overlap between consecutive iterations
        PipeBarrier<PIPE_ALL>();

        uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(loadCount) * sizeof(ValueType);

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyBlockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstAddr], srcLocal, copyParams);
        PipeBarrier<PIPE_MTE3>();

        gmOffset1 += AscendC::GetSortLen<ValueType>(loadCount);
        remain1 -= loadCount;
        dstCumulativeOffset += AscendC::GetSortLen<ValueType>(loadCount);

        mergeInQueue1_.FreeTensor(srcLocal);
    }

    mergeOutQueue_.FreeTensor(dstLocal);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::ExtractAndCopyOut(int64_t batchIdx, uint32_t resultRegion)
{
    int64_t outputOffset = batchIdx * sortAxisNum_;

    // Calculate cache offset for this batch
    // resultRegion: 0 = Ping (offset 0), 1 = Pong (offset batchSortLen)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);
    int64_t resultRegionOffset = (resultRegion == 1) ? batchSortLen : 0;
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2 + resultRegionOffset;

    // After merge, data is stored continuously from cacheBatchOffset
    // Extract in chunks of extractChunkSize_ for output (smaller than ubFactor_ for pipelining)
    
    uint32_t totalElem = sortAxisNum_;
    uint32_t elemProcessed = 0;
    uint32_t cacheOffset = 0;  // Offset within the merged data (in ValueType units)

    while (elemProcessed < totalElem) {
        uint32_t elemCount = (elemProcessed + extractChunkSize_ <= totalElem) ?
                             extractChunkSize_ : (totalElem - elemProcessed);

        LocalTensor<ValueType> cacheLocal = extractInQueue_.AllocTensor<ValueType>();
        int64_t currentCacheOffset = cacheBatchOffset + cacheOffset;

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = AscendC::GetSortLen<ValueType>(elemCount) * sizeof(ValueType);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
        DataCopyPad(cacheLocal, cacheGm_[currentCacheOffset], copyParams, padParams);
        extractInQueue_.EnQue(cacheLocal);

        cacheLocal = extractInQueue_.DeQue<ValueType>();
        LocalTensor<ValueType> valueLocal = outValueQueue_.AllocTensor<ValueType>();
        LocalTensor<uint32_t> indexLocal = outIdxQueue_.AllocTensor<uint32_t>();

        uint32_t extractRepeatTimes = (elemCount + DEALING_EXTRACT_NUM_ONCE - 1) / DEALING_EXTRACT_NUM_ONCE;
        Extract(valueLocal, indexLocal, cacheLocal, extractRepeatTimes);

        // Flip back sign bit for ascending order (was flipped in SortBlockToStruct)
        if constexpr (!isDescend) {
            LocalTensor<int32_t> castTensor = valueLocal.template ReinterpretCast<int32_t>();
            const int32_t XOR_OP_VALUE_FP = 0x80000000;
            Adds(castTensor, castTensor, XOR_OP_VALUE_FP, elemCount);
        }

        outValueQueue_.EnQue(valueLocal);
        outIdxQueue_.EnQue(indexLocal);
        extractInQueue_.FreeTensor(cacheLocal);

        valueLocal = outValueQueue_.DeQue<ValueType>();
        indexLocal = outIdxQueue_.DeQue<uint32_t>();

        DataCopyExtParams outCopyParams;
        outCopyParams.blockCount = 1;
        outCopyParams.blockLen = elemCount * sizeof(ValueType);
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = 0;
        DataCopyPad(outValueGm_[outputOffset + elemProcessed], valueLocal, outCopyParams);

        LocalTensor<int32_t> indexLocalInt32 = indexLocal.template ReinterpretCast<int32_t>();

        // Handle int64 index output: Cast from int32 to int64 (needs 32-byte aligned element count)
        if constexpr (IsSameType<int64_t, IndexType>::value) {
            uint32_t alignedElemCount = ((elemCount + 3) / 4) * 4;  // Cast requires 32B alignment
            LocalTensor<int64_t> indexLocalInt64 = outIdxInt64Queue_.AllocTensor<int64_t>();
            Cast(indexLocalInt64, indexLocalInt32, RoundMode::CAST_NONE, alignedElemCount);
            outIdxInt64Queue_.EnQue(indexLocalInt64);
            indexLocalInt64 = outIdxInt64Queue_.DeQue<int64_t>();
            outCopyParams.blockLen = elemCount * sizeof(int64_t);
            DataCopyPad(outIdxGm_[outputOffset + elemProcessed], indexLocalInt64, outCopyParams);
            outIdxInt64Queue_.FreeTensor(indexLocalInt64);
        } else {
            outCopyParams.blockLen = elemCount * sizeof(int32_t);
            DataCopyPad(outIdxGm_[outputOffset + elemProcessed], indexLocalInt32, outCopyParams);
        }
        outIdxQueue_.FreeTensor(indexLocal);

        outValueQueue_.FreeTensor(valueLocal);

        elemProcessed += elemCount;
        cacheOffset += AscendC::GetSortLen<ValueType>(elemCount);
    }
}

} // namespace Sort

#endif // SORT_MERGE_BIG_BATCH_H
