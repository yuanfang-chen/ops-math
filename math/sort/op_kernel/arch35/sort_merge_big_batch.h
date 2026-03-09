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

    // ubFactor_ (4096) is already large enough and properly aligned for UB operations
    // Sort API temp buffers need 8 bytes per element (same as sort struct format)
    // GetSortLen returns element count in sort struct format (already accounts for value+index)
    uint32_t sortBufferSize = AscendC::GetSortLen<ValueType>(ubFactor_) * sizeof(ValueType);

    // ========== Phase 1: Sort each batch in UB ==========
    // Initialize queues for Phase 1 (Sort)
    // Note: Sort API output is in sort struct format (8 bytes/element: value + index)
    // Buffer layout:
    //   - inQueueX_: input data (4 bytes/element)
    //   - sortedLocalTbuf_: Sort API output, sort struct format (8 bytes/element)
    //   - concatTmpBuf_, sortTmpBuf_: Sort API temp buffers (8 bytes/element)
    //   - indexTmpBuf_: index initialization buffer
    uint32_t sortStructBufferSize = AscendC::GetSortLen<ValueType>(ubFactor_) * sizeof(ValueType);
    
    uint32_t phase1_ub = ubFactor_ * sizeof(ValueType) + sortBufferSize * 3 + ubFactor_ * sizeof(uint32_t);
    printf("PHASE1 UB=%u", phase1_ub);

    pipe_->InitBuffer(inQueueX_, 1, ubFactor_ * sizeof(ValueType));  // Single buffer is sufficient
    pipe_->InitBuffer(concatTmpBuf_, sortBufferSize);  // 8 bytes per element
    pipe_->InitBuffer(sortTmpBuf_, sortBufferSize);    // 8 bytes per element
    pipe_->InitBuffer(sortedLocalTbuf_, sortStructBufferSize);  // Sort API output (8 bytes/element)
    pipe_->InitBuffer(indexTmpBuf_, ubFactor_ * sizeof(uint32_t));

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        SortSingleBatchInUb(inputXGm_, batchIdx * sortAxisNum_);
    }

    // Release Phase 1 UB resources
    pipe_->Reset();

    // ========== Phase 2: Merge sorted blocks ==========
    // Initialize queues for Phase 2 (Merge)
    // Note: Cache data is in sort struct format (8 bytes/element)
    // Use two separate input queues for two-way merge, each holds one block
    // Merge buffer sizes - GetSortLen already accounts for sort struct format
    uint32_t mergeInBlockSize = AscendC::GetSortLen<ValueType>(ubFactor_) * sizeof(ValueType);  // One block
    uint32_t mergeOutBlockSize = AscendC::GetSortLen<ValueType>(2 * ubFactor_) * sizeof(ValueType);  // Two blocks merged
    
    uint32_t phase2_ub = mergeInBlockSize * 2 + mergeOutBlockSize;
    printf("PHASE2 UB=%u", phase2_ub);

    pipe_->InitBuffer(mergeInQueue0_, 1, mergeInBlockSize);  // For block 0
    pipe_->InitBuffer(mergeInQueue1_, 1, mergeInBlockSize);  // For block 1
    pipe_->InitBuffer(mergeOutQueue_, 1, mergeOutBlockSize);  // Merge output

    uint32_t resultRegion = 0;
    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        resultRegion = MergeSingleBatch(batchIdx);
    }

    // Release Phase 2 UB resources
    pipe_->Reset();

    // ========== Phase 3: Extract and copy output ==========
    // Initialize queues for Phase 3 (Extract)
    // Phase 3 uses independent queues from Phase 2, can use DOUBLE_BUFFER for pipelining
    // Load sort struct from cache (size based on ubFactor_), extract in smaller chunks (extractChunkSize_)
    uint32_t extractInSize = AscendC::GetSortLen<ValueType>(extractChunkSize_) * sizeof(ValueType);
    
    uint32_t phase3_ub = extractInSize * DOUBLE_BUFFER + extractChunkSize_ * sizeof(ValueType) * DOUBLE_BUFFER + 
                         extractChunkSize_ * sizeof(uint32_t) * DOUBLE_BUFFER;
    if constexpr (IsSameType<int64_t, IndexType>::value) {
        phase3_ub += extractChunkSize_ * sizeof(int64_t) * DOUBLE_BUFFER;
    }
    printf("PHASE3 UB=%u", phase3_ub);

    pipe_->InitBuffer(extractInQueue_, DOUBLE_BUFFER, extractInSize);  // Double buffer for loading
    pipe_->InitBuffer(outValueQueue_, DOUBLE_BUFFER, extractChunkSize_ * sizeof(ValueType));  // Extract value output
    pipe_->InitBuffer(outIdxQueue_, DOUBLE_BUFFER, extractChunkSize_ * sizeof(uint32_t));  // Extract index output
    // For int64 index output, need separate queue for Cast result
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
    // Process each block of the batch
    for (uint32_t blockId = 0; blockId < blocksPerRow_; blockId++) {
        int64_t elemOffset = blockId * ubFactor_;
        uint32_t actualElem = (elemOffset + ubFactor_ <= sortAxisNum_) ?
                              ubFactor_ : (sortAxisNum_ - elemOffset);

        // Copy input data to UB
        LocalTensor<ValueType> xLocal = inQueueX_.AllocTensor<ValueType>();
        CopyInBlock(inputX[batchOffset], xLocal, blockId, actualElem);
        inQueueX_.EnQue(xLocal);

        // Sort in UB - output is sort struct format (for MrgSort compatibility)
        xLocal = inQueueX_.DeQue<ValueType>();
        
        // baseOffset is the global index offset within this batch
        uint32_t baseOffset = blockId * ubFactor_;
        LocalTensor<ValueType> sortedLocal = sortedLocalTbuf_.Get<ValueType>();
        SortBlockToStruct(xLocal, sortedLocal, actualElem, baseOffset);

        inQueueX_.FreeTensor(xLocal);

        // Copy sorted result (sort struct format) to GM Cache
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
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> tempIndexLocal = indexLocal.template ReinterpretCast<int32_t>();
    ArithProgression<int32_t>(tempIndexLocal, baseOffset, 1, actualElem);
    PipeBarrier<PIPE_ALL>();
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

    // Initialize indices with global offset within the batch
    // baseOffset = blockId * ubFactor_, ensures indices are globally correct across blocks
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

    // Sort API: sortedLocal receives sort struct format (value + index interleaved, 8 bytes/element)
    // This format is compatible with MrgSort input
    AscendC::Sort<ValueType, true>(sortedLocal, concatLocal, indexTmpLocal, sortTmpLocal, sortRepeatTimes);

    // Note: Do NOT flip back here. Keep sign-flipped data in cache for merge.
    // Flip back only happens in ExtractAndCopyOut after all merging is done.
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::CopyOutToCache(
    LocalTensor<ValueType> sortedLocal,
    int64_t batchIdx, uint32_t blockId, uint32_t actualElem)
{
    // Cache layout per core: [batch0 ping][batch0 pong][batch1 ping][batch1 pong]...
    // Each batch: [block0 sort data][block1 sort data]...[aligned to alignNum]
    // Each block stores sort struct format (8 bytes/element: value + index)

    // Calculate offsets
    // Cache stores sort struct format (8 bytes = value + index)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);
    uint32_t blockSortLen = AscendC::GetSortLen<ValueType>(ubFactor_);

    // Cache offset: batch offset (ping-pong) + block offset
    // Each batch has ping-pong double buffer
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;  // *2 for ping-pong
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * blockSortLen;
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;
    

    // Wait for sort completion
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);

    // sortedLocal is in sort struct format (8 bytes/element: value + index interleaved)
    // Copy to GM cache for subsequent MrgSort
    uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(actualElem) * sizeof(ValueType);
    
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyBlockLen;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    // Copy sort struct data to cache
    DataCopyPad(cacheGm_[cacheOffset], sortedLocal, copyParams);
    
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline uint32_t SortMergeBigBatch<ValueType, IndexType, isDescend>::MergeSingleBatch(int64_t batchIdx)
{
    // Iterative two-way merge until only one block remains
    uint32_t numBlocks = blocksPerRow_;
    uint32_t srcBlockElemCount = ubFactor_;  // Elements per block

    // Calculate cache base offset for this batch
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);
    uint32_t blockSortLen = AscendC::GetSortLen<ValueType>(srcBlockElemCount);
    

    // Track cumulative block offsets for correct positioning
    // This is needed because block sizes may vary (especially last block)
    // and we need consistent write/read offset calculation across merge rounds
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

    // Alternate between two cache regions for ping-pong
    // Initial data is in Ping region (offset 0)
    // After each round, result is in opposite region
    uint32_t pingPongFlag = 0;
    uint32_t mergeRounds = 0;

    while (numBlocks > 1) {
        printf("P2 round=%u blocks=%u", mergeRounds, numBlocks);
        uint32_t newNumBlocks = 0;
        uint32_t newBlockOffsets[MAX_BLOCKS_PER_ROW];
        uint32_t newBlockSizes[MAX_BLOCKS_PER_ROW];
        uint32_t cumulativeOffset = 0;  // Track cumulative offset for new blocks

        for (uint32_t i = 0; i < numBlocks; i += 2) {
            printf("P2 pair i=%u", i);
            
            if (i + 1 < numBlocks) {
                // Two-way merge of block i and i+1
                uint32_t elemCount0 = blockSizes[i];
                uint32_t elemCount1 = blockSizes[i + 1];

                // Calculate source/destination offsets
                int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                uint32_t srcOffset0 = blockOffsets[i];
                uint32_t srcOffset1 = blockOffsets[i + 1];
                int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                int64_t dstOffsetBase = cacheBatchOffset + dstRegionOffset;

                // Unified incremental merge for all block sizes
                printf("P2 merge e0=%u e1=%u dst=%ld", elemCount0, elemCount1, dstOffsetBase + cumulativeOffset);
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

                    // Copy in chunks of ubFactor_ to avoid UB overflow
                    // Refactored to use Queue EnQue/DeQue mechanism like merge_sort_big_size.h
                    uint32_t remainElems = elemCount;
                    uint32_t srcChunkOffset = 0;
                    uint32_t dstChunkOffset = 0;
                    
                    printf("P2 odd e=%u", elemCount);
                    while (remainElems > 0) {
                        uint32_t chunkSize = (remainElems > ubFactor_) ? ubFactor_ : remainElems;
                        int64_t srcAddr = srcBaseOffset + AscendC::GetSortLen<ValueType>(srcChunkOffset);
                        int64_t dstAddr = dstBaseOffset + AscendC::GetSortLen<ValueType>(dstChunkOffset);
                        printf("P2 oddchunk s=%ld d=%ld c=%u", srcAddr, dstAddr, chunkSize);
                        
                        // Step 1: Use Queue mechanism - Alloc -> DataCopy -> EnQue
                        LocalTensor<ValueType> tempLocal = mergeInQueue0_.AllocTensor<ValueType>();
                        DataCopyExtParams copyParamsLoad;
                        copyParamsLoad.blockCount = 1;
                        copyParamsLoad.blockLen = AscendC::GetSortLen<ValueType>(chunkSize) * sizeof(ValueType);
                        copyParamsLoad.srcStride = 0;
                        copyParamsLoad.dstStride = 0;
                        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
                        DataCopyPad(tempLocal, cacheGm_[srcAddr], copyParamsLoad, padParams);
                        mergeInQueue0_.EnQue(tempLocal);
                        
                        // Step 2: DeQue provides implicit synchronization
                        tempLocal = mergeInQueue0_.DeQue<ValueType>();
                        
                        // Step 3: Write to destination
                        DataCopyExtParams copyParams;
                        copyParams.blockCount = 1;
                        copyParams.blockLen = AscendC::GetSortLen<ValueType>(chunkSize) * sizeof(ValueType);
                        copyParams.srcStride = 0;
                        copyParams.dstStride = 0;
                        DataCopyPad(cacheGm_[dstAddr], tempLocal, copyParams);
                        
                        // Sync: Wait for UB->GM copy to complete before next chunk
                        PipeBarrier<PIPE_ALL>();
                        
                        mergeInQueue0_.FreeTensor(tempLocal);
                        
                        remainElems -= chunkSize;
                        srcChunkOffset += chunkSize;
                        dstChunkOffset += chunkSize;
                    }

                    // Record new block info
                    newBlockOffsets[newNumBlocks] = cumulativeOffset;
                    newBlockSizes[newNumBlocks] = elemCount;
                    cumulativeOffset += AscendC::GetSortLen<ValueType>(elemCount);
                    newNumBlocks++;
                }
            }
        }

        // Update block tracking for next round
        for (uint32_t i = 0; i < newNumBlocks; i++) {
            blockOffsets[i] = newBlockOffsets[i];
            blockSizes[i] = newBlockSizes[i];
        }
        numBlocks = newNumBlocks;
        pingPongFlag = 1 - pingPongFlag;
        mergeRounds++;
        
    }
    

    // Return final result region: 0 = Ping (offset 0), 1 = Pong (offset batchSortLen)
    // If no merge happened, result is still in initial Ping region
    // After each round, pingPongFlag indicates the region where result is stored
    return (mergeRounds == 0) ? 0 : pingPongFlag;
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::LoadBlockToUb(
    LocalTensor<ValueType> cacheLocal, int64_t batchIdx, uint32_t blockId, uint32_t elemCount, uint32_t blockElemCount)
{
    // Calculate cache offset for this batch and block
    // blockElemCount: current block size (may be larger than ubFactor_ after merge)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = AscendC::GetSortLen<ValueType>(alignNum_);

    // Cache offset: batch offset + block offset
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;  // *2 for ping-pong
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * AscendC::GetSortLen<ValueType>(blockElemCount);
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;

    // Copy data from GM to UB (sort struct format, 8 bytes/element)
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
    // Load block from cache using absolute offset (sort struct format)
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
    printf("INC e0=%u e1=%u dst=%ld", totalElem0, totalElem1, dstOffsetBase);
    // Incremental merge using partial merge (MrgSort with true) in a loop
    // Each chunk loads up to ubFactor_ elements from each source list
    // When one list is exhausted, remaining data is copied directly

    // Track remaining elements in each source list
    uint32_t remain0 = totalElem0;
    uint32_t remain1 = totalElem1;

    // Track current read offsets within each GM source block
    uint32_t gmOffset0 = 0;
    uint32_t gmOffset1 = 0;

    // Track write offset within destination
    uint32_t dstCumulativeOffset = 0;

    // Max elements per list that can fit in UB
    const uint32_t maxPerList = ubFactor_;

    // Allocate output buffer once
    LocalTensor<ValueType> dstLocal = mergeOutQueue_.AllocTensor<ValueType>();

    // Main incremental merge loop
    uint32_t iteration = 0;
    while (remain0 > 0 && remain1 > 0) {
        printf("INCLOOP i=%u r0=%u r1=%u", iteration, remain0, remain1);
        
        // Both lists have data - perform two-way merge
        // Step 1: Load data from GM to UB via Queue mechanism (like big_size)
        uint32_t loadCount0 = (remain0 > maxPerList) ? maxPerList : remain0;
        uint32_t loadCount1 = (remain1 > maxPerList) ? maxPerList : remain1;
        
        int64_t src0Addr = cacheBatchOffset + srcRegionOffset + srcOffset0 + gmOffset0;
        int64_t src1Addr = cacheBatchOffset + srcRegionOffset + srcOffset1 + gmOffset1;

        // Load list 0: Alloc -> DataCopy -> EnQue
        // DataCopyPadExtParams: {isPad=false, rightPadding=0, leftPadding=0, paddingValue=0}
        // No padding needed since we're reading exact element count from sort struct format
        LocalTensor<ValueType> src0Local = mergeInQueue0_.AllocTensor<ValueType>();
        DataCopyExtParams copyParams0;
        copyParams0.blockCount = 1;
        copyParams0.blockLen = AscendC::GetSortLen<ValueType>(loadCount0) * sizeof(ValueType);
        copyParams0.srcStride = 0;
        copyParams0.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams0{false, 0, 0, 0};
        DataCopyPad(src0Local, cacheGm_[src0Addr], copyParams0, padParams0);
        mergeInQueue0_.EnQue(src0Local);

        // Load list 1: Alloc -> DataCopy -> EnQue
        // DataCopyPadExtParams: {isPad=false, rightPadding=0, leftPadding=0, paddingValue=0}
        LocalTensor<ValueType> src1Local = mergeInQueue1_.AllocTensor<ValueType>();
        DataCopyExtParams copyParams1;
        copyParams1.blockCount = 1;
        copyParams1.blockLen = AscendC::GetSortLen<ValueType>(loadCount1) * sizeof(ValueType);
        copyParams1.srcStride = 0;
        copyParams1.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams1{false, 0, 0, 0};
        DataCopyPad(src1Local, cacheGm_[src1Addr], copyParams1, padParams1);
        mergeInQueue1_.EnQue(src1Local);

        // Step 2: DeQue (implicit sync - waits for DataCopy to complete)
        src0Local = mergeInQueue0_.DeQue<ValueType>();
        src1Local = mergeInQueue1_.DeQue<ValueType>();

        // Step 3: Prepare MrgSort parameters and execute
        uint16_t elementCountList[4] = {
            static_cast<uint16_t>(loadCount0),
            static_cast<uint16_t>(loadCount1),
            0, 0
        };
        uint32_t listSortedNums[4] = {0, 0, 0, 0};
        uint16_t validBit = 0b0011;  // Both lists valid
        
        MrgSortSrcList sortList(src0Local, src1Local, src0Local, src0Local);

        // Partial merge - outputs sorted elements until one list exhausted
        MrgSort<ValueType, true>(dstLocal, sortList, elementCountList, listSortedNums, validBit, 1);
        
        // Step 4: Write merged output (direct write, no Queue for output in incremental merge)
        uint32_t mergedCount = listSortedNums[0] + listSortedNums[1];
        int64_t dstAddr = dstOffsetBase + dstCumulativeOffset;
        uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(mergedCount) * sizeof(ValueType);
        
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyBlockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstAddr], dstLocal, copyParams);
        
        // Sync: Wait for UB->GM copy to complete before next iteration
        // This is needed because next iteration may read from overlapping regions
        PipeBarrier<PIPE_ALL>();

        // Update offsets and remaining counts
        uint32_t sortLen0 = AscendC::GetSortLen<ValueType>(listSortedNums[0]);
        uint32_t sortLen1 = AscendC::GetSortLen<ValueType>(listSortedNums[1]);
        uint32_t sortLenMerged = AscendC::GetSortLen<ValueType>(mergedCount);
        
        gmOffset0 += sortLen0;
        gmOffset1 += sortLen1;
        remain0 -= listSortedNums[0];
        remain1 -= listSortedNums[1];
        dstCumulativeOffset += sortLenMerged;

        // Free input tensors after all operations complete
        // Must be called after PipeBarrier<PIPE_ALL>() to ensure:
        // 1. MrgSort has completed (output written to dstLocal)
        // 2. DataCopyPad has completed (dstLocal written to GM)
        // 3. Next iteration can safely reuse these queue buffers
        mergeInQueue0_.FreeTensor(src0Local);
        mergeInQueue1_.FreeTensor(src1Local);
        iteration++;
    }

    // Handle remaining data in list 0 (list 1 exhausted)
    while (remain0 > 0) {
        uint32_t loadCount = (remain0 > maxPerList) ? maxPerList : remain0;
        int64_t srcAddr = cacheBatchOffset + srcRegionOffset + srcOffset0 + gmOffset0;
        int64_t dstAddr = dstOffsetBase + dstCumulativeOffset;

        // Use Queue mechanism: Alloc -> DataCopy -> EnQue -> DeQue
        LocalTensor<ValueType> srcLocal = mergeInQueue0_.AllocTensor<ValueType>();
        DataCopyExtParams copyParams0;
        copyParams0.blockCount = 1;
        copyParams0.blockLen = AscendC::GetSortLen<ValueType>(loadCount) * sizeof(ValueType);
        copyParams0.srcStride = 0;
        copyParams0.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
        DataCopyPad(srcLocal, cacheGm_[srcAddr], copyParams0, padParams);
        mergeInQueue0_.EnQue(srcLocal);
        
        // DeQue provides implicit synchronization
        srcLocal = mergeInQueue0_.DeQue<ValueType>();

        // Direct copy without merge (single list)
        uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(loadCount) * sizeof(ValueType);
        
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyBlockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstAddr], srcLocal, copyParams);
        
        // Sync: Wait for UB->GM copy to complete
        PipeBarrier<PIPE_ALL>();

        gmOffset0 += AscendC::GetSortLen<ValueType>(loadCount);
        remain0 -= loadCount;
        dstCumulativeOffset += AscendC::GetSortLen<ValueType>(loadCount);

        mergeInQueue0_.FreeTensor(srcLocal);
    }

    // Handle remaining data in list 1 (list 0 exhausted)
    while (remain1 > 0) {
        uint32_t loadCount = (remain1 > maxPerList) ? maxPerList : remain1;
        int64_t srcAddr = cacheBatchOffset + srcRegionOffset + srcOffset1 + gmOffset1;
        int64_t dstAddr = dstOffsetBase + dstCumulativeOffset;

        // Use Queue mechanism: Alloc -> DataCopy -> EnQue -> DeQue
        LocalTensor<ValueType> srcLocal = mergeInQueue1_.AllocTensor<ValueType>();
        DataCopyExtParams copyParams0;
        copyParams0.blockCount = 1;
        copyParams0.blockLen = AscendC::GetSortLen<ValueType>(loadCount) * sizeof(ValueType);
        copyParams0.srcStride = 0;
        copyParams0.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
        DataCopyPad(srcLocal, cacheGm_[srcAddr], copyParams0, padParams);
        mergeInQueue1_.EnQue(srcLocal);
        
        // DeQue provides implicit synchronization
        srcLocal = mergeInQueue1_.DeQue<ValueType>();

        // Direct copy without merge (single list)
        uint32_t copyBlockLen = AscendC::GetSortLen<ValueType>(loadCount) * sizeof(ValueType);
        
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = copyBlockLen;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstAddr], srcLocal, copyParams);
        
        // Sync: Wait for UB->GM copy to complete
        PipeBarrier<PIPE_ALL>();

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

        // Load from cache (sort struct format, 8 bytes/element)
        // Data is stored continuously after merge
        LocalTensor<ValueType> cacheLocal = extractInQueue_.AllocTensor<ValueType>();
        int64_t currentCacheOffset = cacheBatchOffset + cacheOffset;

        // Cache stores sort struct format (8 bytes/element)
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = AscendC::GetSortLen<ValueType>(elemCount) * sizeof(ValueType);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
        DataCopyPad(cacheLocal, cacheGm_[currentCacheOffset], copyParams, padParams);
        extractInQueue_.EnQue(cacheLocal);

        // Extract value and index from sort struct
        cacheLocal = extractInQueue_.DeQue<ValueType>();
        LocalTensor<ValueType> valueLocal = outValueQueue_.AllocTensor<ValueType>();
        LocalTensor<uint32_t> indexLocal = outIdxQueue_.AllocTensor<uint32_t>();

        // Extract value and index from sort struct
        // Note: Extract uses actual element count (not aligned) for repeat times calculation
        uint32_t extractRepeatTimes = (elemCount + DEALING_EXTRACT_NUM_ONCE - 1) / DEALING_EXTRACT_NUM_ONCE;
        Extract(valueLocal, indexLocal, cacheLocal, extractRepeatTimes);

        // Flip back sign bit for ascending order
        if constexpr (!isDescend) {
            LocalTensor<int32_t> castTensor = valueLocal.template ReinterpretCast<int32_t>();
            const int32_t XOR_OP_VALUE_FP = 0x80000000;
            Adds(castTensor, castTensor, XOR_OP_VALUE_FP, elemCount);
        }

        // Print extracted results (first 16 and last 16)

        outValueQueue_.EnQue(valueLocal);
        outIdxQueue_.EnQue(indexLocal);
        extractInQueue_.FreeTensor(cacheLocal);

        // Copy to GM output
        valueLocal = outValueQueue_.DeQue<ValueType>();
        indexLocal = outIdxQueue_.DeQue<uint32_t>();

        DataCopyExtParams outCopyParams;
        outCopyParams.blockCount = 1;
        outCopyParams.blockLen = elemCount * sizeof(ValueType);
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = 0;
        DataCopyPad(outValueGm_[outputOffset + elemProcessed], valueLocal, outCopyParams);

        // Handle int32 vs int64 index output
        // Cast index to int32_t first (uint32_t and int32_t are bitwise identical)
        LocalTensor<int32_t> indexLocalInt32 = indexLocal.template ReinterpretCast<int32_t>();
        
        if constexpr (IsSameType<int64_t, IndexType>::value) {
            // For int64 output: Cast uint32_t to int64_t
            // Need to align element count for Cast API (32-byte aligned)
            // Cast processes 32 bytes at a time, for int64 that's 4 elements
            uint32_t alignedElemCount = ((elemCount + 3) / 4) * 4;
            
            // Allocate int64 buffer from dedicated queue
            LocalTensor<int64_t> indexLocalInt64 = outIdxInt64Queue_.AllocTensor<int64_t>();
            
            // Cast from int32_t to int64_t
            Cast(indexLocalInt64, indexLocalInt32, RoundMode::CAST_NONE, alignedElemCount);
            
            // EnQue/DeQue synchronization pattern (matching reference code)
            outIdxInt64Queue_.EnQue(indexLocalInt64);
            indexLocalInt64 = outIdxInt64Queue_.DeQue<int64_t>();
            
            outCopyParams.blockLen = elemCount * sizeof(int64_t);
            DataCopyPad(outIdxGm_[outputOffset + elemProcessed], indexLocalInt64, outCopyParams);
            outIdxInt64Queue_.FreeTensor(indexLocalInt64);
        } else {
            // IndexType = int32_t, use directly
            outCopyParams.blockLen = elemCount * sizeof(int32_t);
            DataCopyPad(outIdxGm_[outputOffset + elemProcessed], indexLocalInt32, outCopyParams);
        }
        outIdxQueue_.FreeTensor(indexLocal);

        outValueQueue_.FreeTensor(valueLocal);

        // Update offsets for next chunk
        elemProcessed += elemCount;
        cacheOffset += AscendC::GetSortLen<ValueType>(elemCount);
    }
}

} // namespace Sort

#endif // SORT_MERGE_BIG_BATCH_H
