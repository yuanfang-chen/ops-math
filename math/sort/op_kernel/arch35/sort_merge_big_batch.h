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

// Sort struct size for fp32 (index + value = 4 + 4 = 8 bytes)
constexpr uint32_t SORT_STRUCT_SIZE_FP32 = 8;
constexpr uint32_t DEALING_CONCAT_NUM_ONCE = 16;
constexpr uint32_t DEALING_SORT_NUM_ONCE = 32;
constexpr uint32_t DEALING_EXTRACT_NUM_ONCE = 32;
constexpr uint32_t MERGE_LIST_MAX_NUM = 2;  // Two-way merge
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
    __aicore__ inline void DoTwoWayMerge(LocalTensor<ValueType> src0Local, LocalTensor<ValueType> src1Local,
        LocalTensor<ValueType> dstLocal, uint32_t elemCount0, uint32_t elemCount1);

    // Helper function to get sort buffer size in elements (32-aligned)
    __aicore__ inline uint32_t GetSortLen(uint32_t elementNum) {
        return ((elementNum + 31) / 32) * 32;
    }
    
    // Helper function to get sort buffer offset
    __aicore__ inline uint32_t GetSortOffset(uint32_t elementNum) {
        return GetSortLen(elementNum);
    }
    
    // Data members
    TPipe* pipe_;
    const SortRegBaseTilingData* tilingData_;
    uint32_t blockIdx_ = 0;
    
    // GM buffers
    GlobalTensor<ValueType> inputXGm_;
    GlobalTensor<ValueType> outValueGm_;
    GlobalTensor<IndexType> outIdxGm_;
    GlobalTensor<uint64_t> cacheGm_;  // TMP_CACHE for intermediate sorted data (sort struct = 8 bytes)
    
    // Tiling parameters
    int64_t batchNum_ = 0;           // Total batch number (B)
    int64_t sortAxisNum_ = 0;        // Sort axis length (N)
    uint32_t blockFactor_ = 0;       // Batch per core
    uint32_t ubFactor_ = 0;          // UB block size for sorting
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

    // Merge queues
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> mergeInQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> mergeOutQueue_;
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
    ubFactor_ = tilingData_->numTileDataSize;       // UB block size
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
    uint32_t perBatchCacheSize = GetSortLen(alignNum_) * 2;  // ping-pong buffer
    uint32_t perCoreCacheSize = perBatchCacheSize * blockFactor_;
    cacheGm_.SetGlobalBuffer((__gm__ uint64_t*)workspace + blockIdx_ * perCoreCacheSize);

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

    uint32_t alignUbFactor = (ubFactor_ + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    // Sort API temp buffers need 8 bytes per element (same as sort struct format)
    uint32_t sortBufferSize = GetSortLen(alignUbFactor) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
    uint32_t mergeBufferSize = GetSortLen(ubFactor_) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element


    // ========== Phase 1: Sort each batch in UB ==========
    // Initialize queues for Phase 1 (Sort)
    // Note: Sort API output is in sort struct format (8 bytes/element: value + index)
    // Buffer layout:
    //   - inQueueX_: input data (4 bytes/element)
    //   - sortedLocalTbuf_: Sort API output, sort struct format (8 bytes/element)
    //   - concatTmpBuf_, sortTmpBuf_: Sort API temp buffers (8 bytes/element)
    //   - indexTmpBuf_: index initialization buffer
    uint32_t sortStructBufferSize = GetSortLen(alignUbFactor) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element

    pipe_->InitBuffer(inQueueX_, 1, alignUbFactor * sizeof(ValueType));  // Single buffer is sufficient
    pipe_->InitBuffer(concatTmpBuf_, sortBufferSize);  // 8 bytes per element
    pipe_->InitBuffer(sortTmpBuf_, sortBufferSize);    // 8 bytes per element
    pipe_->InitBuffer(sortedLocalTbuf_, sortStructBufferSize);  // Sort API output (8 bytes/element)
    pipe_->InitBuffer(indexTmpBuf_, alignUbFactor * sizeof(uint32_t));

    
    // Calculate Phase 1 UB usage for verification
    uint32_t phase1UbUsage = alignUbFactor * sizeof(ValueType) +  // inQueueX_
                             sortBufferSize +  // concatTmpBuf_
                             sortBufferSize +  // sortTmpBuf_
                             sortStructBufferSize +  // sortedLocalTbuf_
                             alignUbFactor * sizeof(uint32_t);  // indexTmpBuf_

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        SortSingleBatchInUb(inputXGm_, batchIdx * sortAxisNum_);
    }

    // Release Phase 1 UB resources
    pipe_->Reset();

    // ========== Phase 2: Merge sorted blocks ==========
    // Initialize queues for Phase 2 (Merge)
    // Note: Cache data is in sort struct format (8 bytes/element)
    // mergeBufferSize should be based on sort struct size
    uint32_t mergeInBlockSize = GetSortLen(ubFactor_) * SORT_STRUCT_SIZE_FP32;
    uint32_t mergeOutBlockSize = GetSortLen(alignNum_) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
    
    pipe_->InitBuffer(mergeInQueue_, DOUBLE_BUFFER, MERGE_LIST_MAX_NUM * mergeInBlockSize);
    pipe_->InitBuffer(mergeOutQueue_, 1, mergeOutBlockSize);  // Single buffer: sync usage
    
    uint32_t phase2UbUsage = DOUBLE_BUFFER * MERGE_LIST_MAX_NUM * mergeInBlockSize +  // mergeInQueue_
                             mergeOutBlockSize;  // mergeOutQueue_ (single buffer)

    uint32_t resultRegion = 0;
    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        resultRegion = MergeSingleBatch(batchIdx);
    }

    // Release Phase 2 UB resources
    pipe_->Reset();

    // ========== Phase 3: Extract and copy output ==========
    // Initialize queues for Phase 3 (Extract)
    // Load sort struct from cache, extract value and index to separate buffers
    pipe_->InitBuffer(mergeInQueue_, DOUBLE_BUFFER, mergeInBlockSize);  // Load sort struct
    pipe_->InitBuffer(outValueQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(ValueType));  // Extract value output
    pipe_->InitBuffer(outIdxQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(uint32_t));  // Extract index output (uint32_t)
    // For int64 index output, need separate queue for Cast result
    uint32_t idxInt64BufferSize = 0;
    if constexpr (IsSameType<int64_t, IndexType>::value) {
        idxInt64BufferSize = DOUBLE_BUFFER * alignUbFactor * sizeof(int64_t);
        pipe_->InitBuffer(outIdxInt64Queue_, DOUBLE_BUFFER, alignUbFactor * sizeof(int64_t));
    }
    
    uint32_t phase3UbUsage = DOUBLE_BUFFER * mergeInBlockSize +
                             DOUBLE_BUFFER * alignUbFactor * sizeof(ValueType) +
                             DOUBLE_BUFFER * alignUbFactor * sizeof(uint32_t) +
                             idxInt64BufferSize;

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
    // Note: Cache stores sort struct format, so each element is 8 bytes
    // GetSortLen returns element count for sort struct (32-aligned)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = GetSortLen(alignNum_);

    // Cache offset: batch offset (ping-pong) + block offset
    // Each batch has ping-pong double buffer
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;  // *2 for ping-pong
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * GetSortOffset(ubFactor_);
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;


    // Wait for sort completion
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);

    // sortedLocal is in sort struct format (8 bytes/element: value + index interleaved)
    // Copy to GM cache for subsequent MrgSort
    uint32_t copyLen = GetSortLen(actualElem);  // Element count in sort struct
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;

    // Copy sort struct data to cache
    DataCopyPad(cacheGm_[cacheOffset].template ReinterpretCast<ValueType>(), sortedLocal, copyParams);
    
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline uint32_t SortMergeBigBatch<ValueType, IndexType, isDescend>::MergeSingleBatch(int64_t batchIdx)
{
    // Iterative two-way merge until only one block remains
    uint32_t numBlocks = blocksPerRow_;
    uint32_t srcBlockElemCount = ubFactor_;  // Elements per block

    // Calculate cache base offset for this batch
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = GetSortLen(alignNum_);

    // Track cumulative block offsets for correct positioning
    // This is needed because block sizes may vary (especially last block)
    // and we need consistent write/read offset calculation across merge rounds
    uint32_t blockOffsets[MAX_BLOCKS_PER_ROW];  // Offset in sort-length units
    uint32_t blockSizes[MAX_BLOCKS_PER_ROW];    // Actual element count per block
    
    // Initialize block offsets and sizes
    for (uint32_t i = 0; i < numBlocks; i++) {
        blockOffsets[i] = i * GetSortLen(srcBlockElemCount);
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
        uint32_t newNumBlocks = 0;
        uint32_t newBlockOffsets[MAX_BLOCKS_PER_ROW];
        uint32_t newBlockSizes[MAX_BLOCKS_PER_ROW];
        uint32_t cumulativeOffset = 0;  // Track cumulative offset for new blocks

        for (uint32_t i = 0; i < numBlocks; i += 2) {
            if (i + 1 < numBlocks) {
                // Two-way merge of block i and i+1
                uint32_t elemCount0 = blockSizes[i];
                uint32_t elemCount1 = blockSizes[i + 1];
                

                // Load two blocks to UB
                LocalTensor<ValueType> src0Local = mergeInQueue_.AllocTensor<ValueType>();
                LocalTensor<ValueType> src1Local = mergeInQueue_.AllocTensor<ValueType>();

                // Calculate source block absolute offsets
                int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                int64_t srcOffset0 = cacheBatchOffset + srcRegionOffset + blockOffsets[i];
                int64_t srcOffset1 = cacheBatchOffset + srcRegionOffset + blockOffsets[i + 1];


                LoadBlockToUbByOffset(src0Local, srcOffset0, elemCount0);
                LoadBlockToUbByOffset(src1Local, srcOffset1, elemCount1);
                mergeInQueue_.EnQue(src0Local);
                mergeInQueue_.EnQue(src1Local);

                // Perform two-way merge
                src0Local = mergeInQueue_.DeQue<ValueType>();
                src1Local = mergeInQueue_.DeQue<ValueType>();
                LocalTensor<ValueType> dstLocal = mergeOutQueue_.AllocTensor<ValueType>();

                DoTwoWayMerge(src0Local, src1Local, dstLocal, elemCount0, elemCount1);

                mergeInQueue_.FreeTensor(src0Local);
                mergeInQueue_.FreeTensor(src1Local);
                mergeOutQueue_.EnQue(dstLocal);

                // Write back to cache (ping-pong)
                dstLocal = mergeOutQueue_.DeQue<ValueType>();

                // Calculate destination offset using cumulative offset
                int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                int64_t dstOffset = cacheBatchOffset + dstRegionOffset + cumulativeOffset;


                DataCopyExtParams copyParams;
                copyParams.blockCount = 1;
                copyParams.blockLen = GetSortLen(elemCount0 + elemCount1) * SORT_STRUCT_SIZE_FP32;
                copyParams.srcStride = 0;
                copyParams.dstStride = 0;
                DataCopyPad(cacheGm_[dstOffset].template ReinterpretCast<ValueType>(), dstLocal, copyParams);

                mergeOutQueue_.FreeTensor(dstLocal);
                
                // Record new block info
                newBlockOffsets[newNumBlocks] = cumulativeOffset;
                newBlockSizes[newNumBlocks] = elemCount0 + elemCount1;
                cumulativeOffset += GetSortLen(elemCount0 + elemCount1);
                newNumBlocks++;
            } else {
                // Odd block, just copy to destination
                uint32_t elemCount = blockSizes[i];
                if (elemCount > 0) {
                    LocalTensor<ValueType> srcLocal = mergeInQueue_.AllocTensor<ValueType>();
                    
                    // Calculate source block absolute offset
                    int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                    int64_t srcOffset = cacheBatchOffset + srcRegionOffset + blockOffsets[i];
                    
                    LoadBlockToUbByOffset(srcLocal, srcOffset, elemCount);
                    mergeInQueue_.EnQue(srcLocal);

                    srcLocal = mergeInQueue_.DeQue<ValueType>();
                    
                    // Target is in opposite region of source
                    int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                    int64_t dstOffset = cacheBatchOffset + dstRegionOffset + cumulativeOffset;

                    DataCopyExtParams copyParams;
                    copyParams.blockCount = 1;
                    copyParams.blockLen = GetSortLen(elemCount) * SORT_STRUCT_SIZE_FP32;
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopyPad(cacheGm_[dstOffset].template ReinterpretCast<ValueType>(), srcLocal, copyParams);

                    mergeInQueue_.FreeTensor(srcLocal);
                    
                    // Record new block info
                    newBlockOffsets[newNumBlocks] = cumulativeOffset;
                    newBlockSizes[newNumBlocks] = elemCount;
                    cumulativeOffset += GetSortLen(elemCount);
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
    uint32_t batchSortLen = GetSortLen(alignNum_);

    // Cache offset: batch offset + block offset
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;  // *2 for ping-pong
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * GetSortLen(blockElemCount);
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;

    // Copy data from GM to UB (sort struct format, 8 bytes/element)
    uint32_t copyLen = GetSortLen(elemCount);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};

    DataCopyPad(cacheLocal, cacheGm_[cacheOffset].template ReinterpretCast<ValueType>(), copyParams, padParams);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::LoadBlockToUbByOffset(
    LocalTensor<ValueType> cacheLocal, int64_t cacheOffset, uint32_t elemCount)
{
    // Load block from cache using absolute offset (sort struct format, 8 bytes/element)
    // This is used during merge to load blocks with correct cumulative offsets
    uint32_t copyLen = GetSortLen(elemCount);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};

    DataCopyPad(cacheLocal, cacheGm_[cacheOffset].template ReinterpretCast<ValueType>(), copyParams, padParams);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::DoTwoWayMerge(
    LocalTensor<ValueType> src0Local, LocalTensor<ValueType> src1Local,
    LocalTensor<ValueType> dstLocal, uint32_t elemCount0, uint32_t elemCount1)
{
    // Prepare MrgSort parameters (must be 4 elements as per API)
    // elementCountList: number of elements in each source list (element = sort struct pair)
    uint16_t elementCountList[4] = {static_cast<uint16_t>(elemCount0), 
                                    static_cast<uint16_t>(elemCount1),
                                    0, 0};
    // listSortedNums: output array, MrgSort writes actual sorted element count per list
    uint32_t listSortedNums[4] = {0, 0, 0, 0};
    // validBit: bit mask indicating which lists are valid (bit 0=list0, bit 1=list1, etc.)
    uint16_t validBit = 0b0011;  // Lists 0 and 1 are valid
    
    // Create source list for 4-way merge API (only first 2 are used based on validBit)
    MrgSortSrcList sortList(src0Local, src1Local, src0Local, src0Local);
    
    // MrgSort template parameter:
    //   false: continue merging until all elements from both lists are processed (full merge)
    //   true: stop merge when shortest list ends (partial merge - NOT what we want)
    MrgSort<ValueType, false>(dstLocal, sortList, elementCountList, listSortedNums, validBit, 1);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::ExtractAndCopyOut(int64_t batchIdx, uint32_t resultRegion)
{
    int64_t outputOffset = batchIdx * sortAxisNum_;

    // Calculate cache offset for this batch
    // resultRegion: 0 = Ping (offset 0), 1 = Pong (offset batchSortLen)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = GetSortLen(alignNum_);
    int64_t resultRegionOffset = (resultRegion == 1) ? batchSortLen : 0;
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2 + resultRegionOffset;


    // After merge, data is stored continuously from cacheBatchOffset
    // Total size is GetSortLen(sortAxisNum_) sort struct elements
    // Extract in chunks of ubFactor_ for output
    
    uint32_t totalElem = sortAxisNum_;
    uint32_t elemProcessed = 0;
    uint32_t cacheOffset = 0;  // Offset within the merged data (in sort struct elements)

    while (elemProcessed < totalElem) {
        uint32_t elemCount = (elemProcessed + ubFactor_ <= totalElem) ?
                             ubFactor_ : (totalElem - elemProcessed);

        // Load from cache (sort struct format, 8 bytes/element)
        // Data is stored continuously after merge
        LocalTensor<ValueType> cacheLocal = mergeInQueue_.AllocTensor<ValueType>();
        int64_t currentCacheOffset = cacheBatchOffset + cacheOffset;

        // Cache stores sort struct format (8 bytes/element)
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = GetSortLen(elemCount) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
        DataCopyPad(cacheLocal, cacheGm_[currentCacheOffset].template ReinterpretCast<ValueType>(), copyParams, padParams);
        mergeInQueue_.EnQue(cacheLocal);

        // Extract value and index from sort struct format
        cacheLocal = mergeInQueue_.DeQue<ValueType>();
        LocalTensor<ValueType> valueLocal = outValueQueue_.AllocTensor<ValueType>();
        LocalTensor<uint32_t> indexLocal = outIdxQueue_.AllocTensor<uint32_t>();

        // Extract value and index from sort struct
        uint32_t extractRepeatTimes = (GetSortLen(elemCount) + DEALING_EXTRACT_NUM_ONCE - 1) / DEALING_EXTRACT_NUM_ONCE;
        Extract(valueLocal, indexLocal, cacheLocal, extractRepeatTimes);

        // Flip back sign bit for ascending order
        if constexpr (!isDescend) {
            LocalTensor<int32_t> castTensor = valueLocal.template ReinterpretCast<int32_t>();
            const int32_t XOR_OP_VALUE_FP = 0x80000000;
            Adds(castTensor, castTensor, XOR_OP_VALUE_FP, elemCount);
        }

        outValueQueue_.EnQue(valueLocal);
        outIdxQueue_.EnQue(indexLocal);
        mergeInQueue_.FreeTensor(cacheLocal);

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
            uint32_t alignedElemCount = GetSortLen(elemCount);
            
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
        cacheOffset += GetSortLen(elemCount);
    }
}

} // namespace Sort

#endif // SORT_MERGE_BIG_BATCH_H
