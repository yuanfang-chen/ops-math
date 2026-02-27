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
 * @tparam T1 Input data type (float)
 * @tparam T2 Index data type (int32_t or int64_t)
 * @tparam isDescend Sort order: true for descending, false for ascending
 */
template <typename T1, typename T2, bool isDescend>
class SortMergeBigBatch {
public:
    __aicore__ inline SortMergeBigBatch() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR value, GM_ADDR indices, GM_ADDR workspace,
        const SortRegBaseTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    // Main processing functions
    __aicore__ inline void ProcessSingleBatch(int64_t batchIdx);
    __aicore__ inline void SortSingleBatchInUb(GlobalTensor<T1> inputX, int64_t batchOffset);
    __aicore__ inline uint32_t MergeSingleBatch(int64_t batchIdx);  // Returns final result region (0=Ping, 1=Pong)
    __aicore__ inline void ExtractAndCopyOut(int64_t batchIdx, uint32_t resultRegion);  // resultRegion: 0=Ping, 1=Pong
    
    // Helper functions
    __aicore__ inline void CopyInBlock(GlobalTensor<T1> inputX, LocalTensor<T1> xLocal, 
        uint32_t blockId, uint32_t actualElem);
    __aicore__ inline void SortBlock(LocalTensor<T1> xLocal, LocalTensor<T1> sortedValueLocal,
        LocalTensor<uint32_t> sortedIndexLocal, uint32_t actualElem, uint32_t baseOffset);
    __aicore__ inline void CopyOutToCache(LocalTensor<T1> sortedValueLocal, 
        LocalTensor<uint32_t> sortedIndexLocal, int64_t batchIdx, uint32_t blockId, uint32_t actualElem);
    __aicore__ inline void InitIndexLocal(LocalTensor<uint32_t> indexLocal, uint32_t baseOffset, uint32_t actualElem);
    
    // Merge helper functions
    __aicore__ inline void LoadBlockToUb(LocalTensor<T1> cacheLocal, int64_t batchIdx, 
        uint32_t blockId, uint32_t elemCount, uint32_t blockElemCount);
    __aicore__ inline void LoadBlockToUbByOffset(LocalTensor<T1> cacheLocal, int64_t cacheOffset,
        uint32_t elemCount);
    __aicore__ inline void DoTwoWayMerge(LocalTensor<T1> src0Local, LocalTensor<T1> src1Local,
        LocalTensor<T1> dstLocal, uint32_t elemCount0, uint32_t elemCount1);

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
    GlobalTensor<T1> inputXGm_;
    GlobalTensor<T1> outValueGm_;
    GlobalTensor<T2> outIdxGm_;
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
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueX_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outValueQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outIdxQueue_;
    
    // Temp buffers for Sort API
    TBuf<TPosition::VECCALC> concatTmpBuf_;
    TBuf<TPosition::VECCALC> sortTmpBuf_;
    TBuf<TPosition::VECCALC> sortedValueTmpBuf_;
    TBuf<TPosition::VECCALC> indexTmpBuf_;
    
    // Merge queues
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> mergeInQueue_;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> mergeOutQueue_;
};

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::Init(GM_ADDR x, GM_ADDR value, GM_ADDR indices,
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
    inputXGm_.SetGlobalBuffer((__gm__ T1*)x);
    outValueGm_.SetGlobalBuffer((__gm__ T1*)value);
    outIdxGm_.SetGlobalBuffer((__gm__ T2*)indices);
    
    // Cache stores sort struct data (8 bytes per element: index + value)
    // Each core has its own cache region
    cacheGm_.SetGlobalBuffer((__gm__ uint64_t*)workspace);

    // Note: Queue/Buffer initialization is deferred to Process() per phase
    // to optimize UB usage. Each phase initializes only what it needs.
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::Process()
{
    // Calculate batch range for this core
    int64_t startBatch = blockIdx_ * blockFactor_;
    int64_t endBatch = (startBatch + blockFactor_ < batchNum_) ? 
                       (startBatch + blockFactor_) : batchNum_;

    if (startBatch >= batchNum_) {
        return;  // This core has no work
    }

    uint32_t alignUbFactor = (ubFactor_ + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    uint32_t sortBufferSize = GetSortLen(alignUbFactor) * sizeof(T1);
    uint32_t mergeBufferSize = GetSortLen(ubFactor_) * sizeof(T1);

    // ========== Phase 1: Sort each batch in UB ==========
    // Initialize queues for Phase 1 (Sort)
    pipe_->InitBuffer(inQueueX_, DOUBLE_BUFFER, alignUbFactor * sizeof(T1));
    pipe_->InitBuffer(outValueQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(T1));
    pipe_->InitBuffer(outIdxQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(uint32_t));
    pipe_->InitBuffer(concatTmpBuf_, sortBufferSize);
    pipe_->InitBuffer(sortTmpBuf_, sortBufferSize);
    pipe_->InitBuffer(sortedValueTmpBuf_, sortBufferSize);
    pipe_->InitBuffer(indexTmpBuf_, alignUbFactor * sizeof(uint32_t));

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        SortSingleBatchInUb(inputXGm_, batchIdx * sortAxisNum_);
    }

    // Sync all cores after Phase 1
    SyncAll();

    // Release Phase 1 UB resources
    pipe_->Reset();

    // ========== Phase 2: Merge sorted blocks ==========
    // Initialize queues for Phase 2 (Merge)
    pipe_->InitBuffer(mergeInQueue_, DOUBLE_BUFFER, MERGE_LIST_MAX_NUM * mergeBufferSize);
    pipe_->InitBuffer(mergeOutQueue_, DOUBLE_BUFFER, mergeBufferSize);

    uint32_t resultRegion = 0;
    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        resultRegion = MergeSingleBatch(batchIdx);
    }

    // Release Phase 2 UB resources
    pipe_->Reset();

    // ========== Phase 3: Extract and copy output ==========
    // Initialize queues for Phase 3 (Extract)
    pipe_->InitBuffer(mergeInQueue_, DOUBLE_BUFFER, mergeBufferSize);
    pipe_->InitBuffer(outValueQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(T1));
    pipe_->InitBuffer(outIdxQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(uint32_t));

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        ExtractAndCopyOut(batchIdx, resultRegion);
    }
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::SortSingleBatchInUb(
    GlobalTensor<T1> inputX, int64_t batchOffset)
{
    // Process each block of the batch
    for (uint32_t blockId = 0; blockId < blocksPerRow_; blockId++) {
        int64_t elemOffset = blockId * ubFactor_;
        uint32_t actualElem = (elemOffset + ubFactor_ <= sortAxisNum_) ? 
                              ubFactor_ : (sortAxisNum_ - elemOffset);
        
        // Copy input data to UB
        LocalTensor<T1> xLocal = inQueueX_.AllocTensor<T1>();
        CopyInBlock(inputX[batchOffset], xLocal, blockId, actualElem);
        inQueueX_.EnQue(xLocal);
        
        // Sort in UB
        xLocal = inQueueX_.DeQue<T1>();
        LocalTensor<T1> sortedValueLocal = outValueQueue_.AllocTensor<T1>();
        LocalTensor<uint32_t> sortedIndexLocal = outIdxQueue_.AllocTensor<uint32_t>();
        
        // baseOffset is the global index offset within this batch
        uint32_t baseOffset = blockId * ubFactor_;
        SortBlock(xLocal, sortedValueLocal, sortedIndexLocal, actualElem, baseOffset);
        
        inQueueX_.FreeTensor(xLocal);
        outValueQueue_.EnQue(sortedValueLocal);
        outIdxQueue_.EnQue(sortedIndexLocal);
        
        // Copy sorted result to GM Cache
        sortedValueLocal = outValueQueue_.DeQue<T1>();
        sortedIndexLocal = outIdxQueue_.DeQue<uint32_t>();
        CopyOutToCache(sortedValueLocal, sortedIndexLocal, batchOffset / sortAxisNum_, blockId, actualElem);
        outValueQueue_.FreeTensor(sortedValueLocal);
        outIdxQueue_.FreeTensor(sortedIndexLocal);
    }
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::CopyInBlock(
    GlobalTensor<T1> inputX, LocalTensor<T1> xLocal, uint32_t blockId, uint32_t actualElem)
{
    uint32_t alignSize = (actualElem + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    
    // Fill with default value (NAN for ascending, -INF for descending)
    T1 defaultValue = isDescend ? static_cast<T1>(-INFINITY) : static_cast<T1>(NAN);
    Duplicate(xLocal, defaultValue, alignSize);
    
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
    
    // Copy actual data with padding
    uint32_t currTileSizeAlign = Align(actualElem, sizeof(T1));
    
    DataCopyPadExtParams<T1> padParams;
    padParams.isPad = true;
    padParams.rightPadding = currTileSizeAlign - actualElem;
    padParams.paddingValue = defaultValue;
    
    DataCopyExtParams dataCopyParam;
    dataCopyParam.blockCount = 1;
    dataCopyParam.blockLen = actualElem * sizeof(T1);
    dataCopyParam.srcStride = 0;
    dataCopyParam.dstStride = 0;
    
    DataCopyPad(xLocal, inputX[blockId * ubFactor_], dataCopyParam, padParams);
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::InitIndexLocal(
    LocalTensor<uint32_t> indexLocal, uint32_t baseOffset, uint32_t actualElem)
{
    // Initialize index: baseOffset, baseOffset+1, ..., baseOffset+actualElem-1
    PipeBarrier<PIPE_ALL>();
    LocalTensor<int32_t> tempIndexLocal = indexLocal.template ReinterpretCast<int32_t>();
    ArithProgression<int32_t>(tempIndexLocal, baseOffset, 1, actualElem);
    PipeBarrier<PIPE_ALL>();
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::SortBlock(
    LocalTensor<T1> xLocal, LocalTensor<T1> sortedValueLocal, 
    LocalTensor<uint32_t> sortedIndexLocal, uint32_t actualElem, uint32_t baseOffset)
{
    uint32_t alignSize = (actualElem + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    uint32_t sortRepeatTimes = (alignSize + DEALING_SORT_NUM_ONCE - 1) / DEALING_SORT_NUM_ONCE;
    uint32_t concatRepeatTimes = (alignSize + DEALING_CONCAT_NUM_ONCE - 1) / DEALING_CONCAT_NUM_ONCE;
    
    // Get temp buffers
    LocalTensor<T1> concatTmpLocal = concatTmpBuf_.Get<T1>();
    LocalTensor<T1> sortTmpLocal = sortTmpBuf_.Get<T1>();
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
    LocalTensor<T1> concatLocal;
    Concat(concatLocal, xLocal, concatTmpLocal, concatRepeatTimes);
    AscendC::Sort<T1, true>(sortedValueLocal, concatLocal, indexTmpLocal, sortTmpLocal, sortRepeatTimes);
    
    // Copy index result
    Copy(sortedIndexLocal, indexTmpLocal, alignSize);
    
    // Note: Do NOT flip back here. Keep sign-flipped data in cache for merge.
    // Flip back only happens in ExtractAndCopyOut after all merging is done.
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::CopyOutToCache(
    LocalTensor<T1> sortedValueLocal, LocalTensor<uint32_t> sortedIndexLocal,
    int64_t batchIdx, uint32_t blockId, uint32_t actualElem)
{
    // Cache layout per core: [batch0 ping][batch0 pong][batch1 ping][batch1 pong]...
    // Each batch: [block0 sort data][block1 sort data]...[aligned to alignNum]
    
    // Calculate offsets using GetSortLen/GetSortOffset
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
    
    // Sort API output (sortedValueLocal) is already in sort struct format
    // Directly copy to GM cache for subsequent merge
    // Note: sortedIndexLocal is not needed as index is embedded in sort struct
    uint32_t copyLen = GetSortLen(actualElem);
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen * sizeof(T1);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    
    // Reinterpret cache as T1 for DataCopyPad (sort struct layout compatibility)
    // cacheGm_[cacheOffset].ReinterpretCast<T1>() returns GlobalTensor<T1>
    DataCopyPad(cacheGm_[cacheOffset].template ReinterpretCast<T1>(), sortedValueLocal, copyParams);
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline uint32_t SortMergeBigBatch<T1, T2, isDescend>::MergeSingleBatch(int64_t batchIdx)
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
                LocalTensor<T1> src0Local = mergeInQueue_.AllocTensor<T1>();
                LocalTensor<T1> src1Local = mergeInQueue_.AllocTensor<T1>();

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
                src0Local = mergeInQueue_.DeQue<T1>();
                src1Local = mergeInQueue_.DeQue<T1>();
                LocalTensor<T1> dstLocal = mergeOutQueue_.AllocTensor<T1>();

                DoTwoWayMerge(src0Local, src1Local, dstLocal, elemCount0, elemCount1);

                mergeInQueue_.FreeTensor(src0Local);
                mergeInQueue_.FreeTensor(src1Local);
                mergeOutQueue_.EnQue(dstLocal);

                // Write back to cache (ping-pong)
                dstLocal = mergeOutQueue_.DeQue<T1>();

                // Calculate destination offset using cumulative offset
                int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                int64_t dstOffset = cacheBatchOffset + dstRegionOffset + cumulativeOffset;

                DataCopyExtParams copyParams;
                copyParams.blockCount = 1;
                copyParams.blockLen = GetSortLen(elemCount0 + elemCount1) * sizeof(T1);
                copyParams.srcStride = 0;
                copyParams.dstStride = 0;
                DataCopyPad(cacheGm_[dstOffset].template ReinterpretCast<T1>(), dstLocal, copyParams);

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
                    LocalTensor<T1> srcLocal = mergeInQueue_.AllocTensor<T1>();
                    
                    // Calculate source block absolute offset
                    int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                    int64_t srcOffset = cacheBatchOffset + srcRegionOffset + blockOffsets[i];
                    
                    LoadBlockToUbByOffset(srcLocal, srcOffset, elemCount);
                    mergeInQueue_.EnQue(srcLocal);

                    srcLocal = mergeInQueue_.DeQue<T1>();
                    
                    // Target is in opposite region of source
                    int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                    int64_t dstOffset = cacheBatchOffset + dstRegionOffset + cumulativeOffset;

                    DataCopyExtParams copyParams;
                    copyParams.blockCount = 1;
                    copyParams.blockLen = GetSortLen(elemCount) * sizeof(T1);
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopyPad(cacheGm_[dstOffset].template ReinterpretCast<T1>(), srcLocal, copyParams);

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

        // Need sync between iterations
        SyncAll();
    }

    // Return final result region: 0 = Ping (offset 0), 1 = Pong (offset batchSortLen)
    // If no merge happened, result is still in initial Ping region
    // After each round, pingPongFlag indicates the region where result is stored
    return (mergeRounds == 0) ? 0 : pingPongFlag;
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::LoadBlockToUb(
    LocalTensor<T1> cacheLocal, int64_t batchIdx, uint32_t blockId, uint32_t elemCount, uint32_t blockElemCount)
{
    // Calculate cache offset for this batch and block
    // blockElemCount: current block size (may be larger than ubFactor_ after merge)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = GetSortLen(alignNum_);

    // Cache offset: batch offset + block offset
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;  // *2 for ping-pong
    int64_t cacheBlockOffset = static_cast<int64_t>(blockId) * GetSortLen(blockElemCount);
    int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;

    // Copy data from GM to UB
    uint32_t copyLen = GetSortLen(elemCount);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen * sizeof(T1);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T1> padParams{false, 0, 0, 0};

    DataCopyPad(cacheLocal, cacheGm_[cacheOffset].template ReinterpretCast<T1>(), copyParams, padParams);
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::LoadBlockToUbByOffset(
    LocalTensor<T1> cacheLocal, int64_t cacheOffset, uint32_t elemCount)
{
    // Load block from cache using absolute offset
    // This is used during merge to load blocks with correct cumulative offsets
    uint32_t copyLen = GetSortLen(elemCount);

    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = copyLen * sizeof(T1);
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    DataCopyPadExtParams<T1> padParams{false, 0, 0, 0};

    DataCopyPad(cacheLocal, cacheGm_[cacheOffset].template ReinterpretCast<T1>(), copyParams, padParams);
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::DoTwoWayMerge(
    LocalTensor<T1> src0Local, LocalTensor<T1> src1Local,
    LocalTensor<T1> dstLocal, uint32_t elemCount0, uint32_t elemCount1)
{
    // Prepare MrgSort parameters
    // MrgSort API requires elementCountList and listSortedNums to have 4 elements
    uint16_t elementCountList[4] = {static_cast<uint16_t>(elemCount0), 
                                    static_cast<uint16_t>(elemCount1),
                                    0, 0};  // Only first 2 are used for 2-way merge
    uint32_t listSortedNums[4] = {0};  // API requires 4 elements
    uint16_t validBit = 0b0011;  // Both lists valid (bit 0 and 1)
    
    // Create source list - for 2-way merge, repeat src0 for unused slots
    MrgSortSrcList sortList(src0Local, src1Local, src0Local, src0Local);
    
    // Perform merge using T1 (float) as template parameter
    MrgSort<T1, true>(dstLocal, sortList, elementCountList, listSortedNums, validBit, 1);
}

template <typename T1, typename T2, bool isDescend>
__aicore__ inline void SortMergeBigBatch<T1, T2, isDescend>::ExtractAndCopyOut(int64_t batchIdx, uint32_t resultRegion)
{
    int64_t outputOffset = batchIdx * sortAxisNum_;
    
    // Calculate cache offset for this batch
    // resultRegion: 0 = Ping (offset 0), 1 = Pong (offset batchSortLen)
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = GetSortLen(alignNum_);
    int64_t resultRegionOffset = (resultRegion == 1) ? batchSortLen : 0;
    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2 + resultRegionOffset;
    
    // Calculate how many blocks to copy (exclude padding)
    uint32_t moveBlocks = (sortAxisNum_ + ubFactor_ - 1) / ubFactor_;
    
    // Process each block
    for (uint32_t i = 0; i < moveBlocks; i++) {
        uint32_t elemStart = i * ubFactor_;
        uint32_t elemCount = (elemStart + ubFactor_ <= sortAxisNum_) ?
                             ubFactor_ : (sortAxisNum_ - elemStart);
        
        // Load from cache
        LocalTensor<T1> cacheLocal = mergeInQueue_.AllocTensor<T1>();
        int64_t cacheBlockOffset = i * GetSortOffset(ubFactor_);
        int64_t cacheOffset = cacheBatchOffset + cacheBlockOffset;
        
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = GetSortLen(elemCount) * sizeof(T1);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<T1> padParams{false, 0, 0, 0};
        DataCopyPad(cacheLocal, cacheGm_[cacheOffset].template ReinterpretCast<T1>(), copyParams, padParams);
        mergeInQueue_.EnQue(cacheLocal);
        
        // Extract value and index
        cacheLocal = mergeInQueue_.DeQue<T1>();
        LocalTensor<T1> valueLocal = outValueQueue_.AllocTensor<T1>();
        LocalTensor<uint32_t> indexLocal = outIdxQueue_.AllocTensor<uint32_t>();
        
        // Extract value and index from sort struct
        uint32_t extractRepeatTimes = (elemCount + DEALING_EXTRACT_NUM_ONCE - 1) / DEALING_EXTRACT_NUM_ONCE;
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
        valueLocal = outValueQueue_.DeQue<T1>();
        indexLocal = outIdxQueue_.DeQue<uint32_t>();
        
        DataCopyExtParams outCopyParams;
        outCopyParams.blockCount = 1;
        outCopyParams.blockLen = elemCount * sizeof(T1);
        outCopyParams.srcStride = 0;
        outCopyParams.dstStride = 0;
        DataCopyPad(outValueGm_[outputOffset + elemStart], valueLocal, outCopyParams);
        
        // Handle int32 vs int64 index output
        // Note: indexLocal is uint32_t, need to reinterpret/cast to match T2 (int32_t or int64_t)
        if constexpr (IsSameType<int64_t, T2>::value) {
            // Cast uint32_t to int64_t
            LocalTensor<int64_t> indexLocalInt64 = indexLocal.template ReinterpretCast<int64_t>();
            Cast(indexLocalInt64, indexLocal.template ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, elemCount);
            outCopyParams.blockLen = elemCount * sizeof(int64_t);
            DataCopyPad(outIdxGm_[outputOffset + elemStart], indexLocalInt64, outCopyParams);
        } else {
            // T2 = int32_t, reinterpret uint32_t to int32_t (bitwise identical)
            outCopyParams.blockLen = elemCount * sizeof(int32_t);
            DataCopyPad(outIdxGm_[outputOffset + elemStart], indexLocal.template ReinterpretCast<int32_t>(), outCopyParams);
        }
        
        outValueQueue_.FreeTensor(valueLocal);
        outIdxQueue_.FreeTensor(indexLocal);
    }
}

} // namespace Sort

#endif // SORT_MERGE_BIG_BATCH_H
