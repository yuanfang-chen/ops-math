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
    
    // Incremental merge helper for large blocks that exceed UB capacity
    // Uses partial merge (MrgSort with true) in a loop to process data in chunks
    __aicore__ inline void DoIncrementalMerge(int64_t srcRegionOffset, int64_t cacheBatchOffset,
        uint32_t srcOffset0, uint32_t srcOffset1, int64_t dstOffsetBase,
        uint32_t totalElem0, uint32_t totalElem1);

    // Helper function to get sort buffer size in elements (4-aligned)
    __aicore__ inline uint32_t GetSortLen(uint32_t elementNum) {
        return ((elementNum + 3) / 4) * 4;
    }
    
    // Helper function to print tensor - prints first 16 and last 16 elements
    template <typename T>
    __aicore__ inline void PrintTensor(LocalTensor<T> tensor, uint32_t count) {
        if (count == 0) return;
        
        uint32_t printCount = (count < 16) ? count : 16;
        
        // Print first 16
        printf("[HEAD first %u]:", printCount);
        for (uint32_t i = 0; i < printCount; i += 16) {
            uint32_t end = (i + 16 < printCount) ? i + 16 : printCount;
            uint32_t i0 = i;
            uint32_t i1 = (i + 1 < end) ? i + 1 : i;
            uint32_t i2 = (i + 2 < end) ? i + 2 : i;
            uint32_t i3 = (i + 3 < end) ? i + 3 : i;
            uint32_t i4 = (i + 4 < end) ? i + 4 : i;
            uint32_t i5 = (i + 5 < end) ? i + 5 : i;
            uint32_t i6 = (i + 6 < end) ? i + 6 : i;
            uint32_t i7 = (i + 7 < end) ? i + 7 : i;
            uint32_t i8 = (i + 8 < end) ? i + 8 : i;
            uint32_t i9 = (i + 9 < end) ? i + 9 : i;
            uint32_t i10 = (i + 10 < end) ? i + 10 : i;
            uint32_t i11 = (i + 11 < end) ? i + 11 : i;
            uint32_t i12 = (i + 12 < end) ? i + 12 : i;
            uint32_t i13 = (i + 13 < end) ? i + 13 : i;
            uint32_t i14 = (i + 14 < end) ? i + 14 : i;
            uint32_t i15 = (i + 15 < end) ? i + 15 : i;
            printf("idx %u:\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f", i,
                static_cast<float>(tensor.GetValue(i0)),
                static_cast<float>(tensor.GetValue(i1)),
                static_cast<float>(tensor.GetValue(i2)),
                static_cast<float>(tensor.GetValue(i3)),
                static_cast<float>(tensor.GetValue(i4)),
                static_cast<float>(tensor.GetValue(i5)),
                static_cast<float>(tensor.GetValue(i6)),
                static_cast<float>(tensor.GetValue(i7)),
                static_cast<float>(tensor.GetValue(i8)),
                static_cast<float>(tensor.GetValue(i9)),
                static_cast<float>(tensor.GetValue(i10)),
                static_cast<float>(tensor.GetValue(i11)),
                static_cast<float>(tensor.GetValue(i12)),
                static_cast<float>(tensor.GetValue(i13)),
                static_cast<float>(tensor.GetValue(i14)),
                static_cast<float>(tensor.GetValue(i15)));
        }
        
        // Print last 16 if there are more than 16 elements
        if (count > 16) {
            printf("\n[TAIL last %u]:", printCount);
            uint32_t startIdx = count - printCount;
            for (uint32_t i = startIdx; i < count; i += 16) {
                uint32_t end = (i + 16 < count) ? i + 16 : count;
                uint32_t i0 = i;
                uint32_t i1 = (i + 1 < end) ? i + 1 : i;
                uint32_t i2 = (i + 2 < end) ? i + 2 : i;
                uint32_t i3 = (i + 3 < end) ? i + 3 : i;
                uint32_t i4 = (i + 4 < end) ? i + 4 : i;
                uint32_t i5 = (i + 5 < end) ? i + 5 : i;
                uint32_t i6 = (i + 6 < end) ? i + 6 : i;
                uint32_t i7 = (i + 7 < end) ? i + 7 : i;
                uint32_t i8 = (i + 8 < end) ? i + 8 : i;
                uint32_t i9 = (i + 9 < end) ? i + 9 : i;
                uint32_t i10 = (i + 10 < end) ? i + 10 : i;
                uint32_t i11 = (i + 11 < end) ? i + 11 : i;
                uint32_t i12 = (i + 12 < end) ? i + 12 : i;
                uint32_t i13 = (i + 13 < end) ? i + 13 : i;
                uint32_t i14 = (i + 14 < end) ? i + 14 : i;
                uint32_t i15 = (i + 15 < end) ? i + 15 : i;
                printf("idx %u:\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f", i,
                    static_cast<float>(tensor.GetValue(i0)),
                    static_cast<float>(tensor.GetValue(i1)),
                    static_cast<float>(tensor.GetValue(i2)),
                    static_cast<float>(tensor.GetValue(i3)),
                    static_cast<float>(tensor.GetValue(i4)),
                    static_cast<float>(tensor.GetValue(i5)),
                    static_cast<float>(tensor.GetValue(i6)),
                    static_cast<float>(tensor.GetValue(i7)),
                    static_cast<float>(tensor.GetValue(i8)),
                    static_cast<float>(tensor.GetValue(i9)),
                    static_cast<float>(tensor.GetValue(i10)),
                    static_cast<float>(tensor.GetValue(i11)),
                    static_cast<float>(tensor.GetValue(i12)),
                    static_cast<float>(tensor.GetValue(i13)),
                    static_cast<float>(tensor.GetValue(i14)),
                    static_cast<float>(tensor.GetValue(i15)));
            }
        }
    }
    
    // Helper function to print sort struct format (value + index interleaved, 8 bytes per pair)
    // Sort struct layout: [float value, uint32_t index] = 8 bytes per element
    // Note: Tool auto-adds newline after EACH printf, so print one line in a single call
    __aicore__ inline void PrintSortStruct(LocalTensor<ValueType> tensor, uint32_t pairCount) {
        PrintSortStructHeadTail(tensor, pairCount, 16);  // Default: print first 16
    }
    
    // Print first N and last N elements of sort struct
    __aicore__ inline void PrintSortStructHeadTail(LocalTensor<ValueType> tensor, uint32_t pairCount, uint32_t n) {
        if (pairCount == 0) return;
        
        auto tensorUint32 = tensor.template ReinterpretCast<uint32_t>();
        uint32_t printCount = (pairCount < n) ? pairCount : n;
        
        printf("[HEAD first %u of %u]:", printCount, pairCount);
        // Print first n elements
        for (uint32_t i = 0; i < printCount; i += 4) {
            uint32_t end = (i + 4 < printCount) ? i + 4 : printCount;
            uint32_t valBits0 = tensorUint32.GetValue(i * 2);
            uint32_t idx0 = tensorUint32.GetValue(i * 2 + 1);
            uint32_t valBits1 = (i + 1 < end) ? tensorUint32.GetValue((i + 1) * 2) : 0;
            uint32_t idx1 = (i + 1 < end) ? tensorUint32.GetValue((i + 1) * 2 + 1) : 0;
            uint32_t valBits2 = (i + 2 < end) ? tensorUint32.GetValue((i + 2) * 2) : 0;
            uint32_t idx2 = (i + 2 < end) ? tensorUint32.GetValue((i + 2) * 2 + 1) : 0;
            uint32_t valBits3 = (i + 3 < end) ? tensorUint32.GetValue((i + 3) * 2) : 0;
            uint32_t idx3 = (i + 3 < end) ? tensorUint32.GetValue((i + 3) * 2 + 1) : 0;
            float val0 = *(float*)&valBits0;
            float val1 = *(float*)&valBits1;
            float val2 = *(float*)&valBits2;
            float val3 = *(float*)&valBits3;
            
            if (end - i == 1) {
                printf("[%f,%u]", val0, idx0);
            } else if (end - i == 2) {
                printf("[%f,%u] [%f,%u]", val0, idx0, val1, idx1);
            } else if (end - i == 3) {
                printf("[%f,%u] [%f,%u] [%f,%u]", val0, idx0, val1, idx1, val2, idx2);
            } else {
                printf("[%f,%u] [%f,%u] [%f,%u] [%f,%u]", val0, idx0, val1, idx1, val2, idx2, val3, idx3);
            }
        }
        
        // Print last n elements if there are more than n elements
        if (pairCount > n) {
            printf("\n[TAIL last %u of %u]:", printCount, pairCount);
            uint32_t startIdx = pairCount - printCount;
            for (uint32_t i = startIdx; i < pairCount; i += 4) {
                uint32_t end = (i + 4 < pairCount) ? i + 4 : pairCount;
                uint32_t valBits0 = tensorUint32.GetValue(i * 2);
                uint32_t idx0 = tensorUint32.GetValue(i * 2 + 1);
                uint32_t valBits1 = (i + 1 < end) ? tensorUint32.GetValue((i + 1) * 2) : 0;
                uint32_t idx1 = (i + 1 < end) ? tensorUint32.GetValue((i + 1) * 2 + 1) : 0;
                uint32_t valBits2 = (i + 2 < end) ? tensorUint32.GetValue((i + 2) * 2) : 0;
                uint32_t idx2 = (i + 2 < end) ? tensorUint32.GetValue((i + 2) * 2 + 1) : 0;
                uint32_t valBits3 = (i + 3 < end) ? tensorUint32.GetValue((i + 3) * 2) : 0;
                uint32_t idx3 = (i + 3 < end) ? tensorUint32.GetValue((i + 3) * 2 + 1) : 0;
                float val0 = *(float*)&valBits0;
                float val1 = *(float*)&valBits1;
                float val2 = *(float*)&valBits2;
                float val3 = *(float*)&valBits3;
                
                if (end - i == 1) {
                    printf("[%f,%u]", val0, idx0);
                } else if (end - i == 2) {
                    printf("[%f,%u] [%f,%u]", val0, idx0, val1, idx1);
                } else if (end - i == 3) {
                    printf("[%f,%u] [%f,%u] [%f,%u]", val0, idx0, val1, idx1, val2, idx2);
                } else {
                    printf("[%f,%u] [%f,%u] [%f,%u] [%f,%u]", val0, idx0, val1, idx1, val2, idx2, val3, idx3);
                }
            }
        }
    }
    
    // Helper function to print GM tensor using printf (16 elements per line with tab)
    template <typename T>
    __aicore__ inline void PrintGlobalTensor(GlobalTensor<T> tensor, uint32_t count) {
        for (uint32_t i = 0; i < count; i += 16) {
            uint32_t i0 = i;
            uint32_t i1 = (i + 1 < count) ? i + 1 : i;
            uint32_t i2 = (i + 2 < count) ? i + 2 : i;
            uint32_t i3 = (i + 3 < count) ? i + 3 : i;
            uint32_t i4 = (i + 4 < count) ? i + 4 : i;
            uint32_t i5 = (i + 5 < count) ? i + 5 : i;
            uint32_t i6 = (i + 6 < count) ? i + 6 : i;
            uint32_t i7 = (i + 7 < count) ? i + 7 : i;
            uint32_t i8 = (i + 8 < count) ? i + 8 : i;
            uint32_t i9 = (i + 9 < count) ? i + 9 : i;
            uint32_t i10 = (i + 10 < count) ? i + 10 : i;
            uint32_t i11 = (i + 11 < count) ? i + 11 : i;
            uint32_t i12 = (i + 12 < count) ? i + 12 : i;
            uint32_t i13 = (i + 13 < count) ? i + 13 : i;
            uint32_t i14 = (i + 14 < count) ? i + 14 : i;
            uint32_t i15 = (i + 15 < count) ? i + 15 : i;
            printf("idx %u:\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f\t%f", i,
                static_cast<float>(tensor.GetValue(i0)),
                static_cast<float>(tensor.GetValue(i1)),
                static_cast<float>(tensor.GetValue(i2)),
                static_cast<float>(tensor.GetValue(i3)),
                static_cast<float>(tensor.GetValue(i4)),
                static_cast<float>(tensor.GetValue(i5)),
                static_cast<float>(tensor.GetValue(i6)),
                static_cast<float>(tensor.GetValue(i7)),
                static_cast<float>(tensor.GetValue(i8)),
                static_cast<float>(tensor.GetValue(i9)),
                static_cast<float>(tensor.GetValue(i10)),
                static_cast<float>(tensor.GetValue(i11)),
                static_cast<float>(tensor.GetValue(i12)),
                static_cast<float>(tensor.GetValue(i13)),
                static_cast<float>(tensor.GetValue(i14)),
                static_cast<float>(tensor.GetValue(i15)));
        }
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
    ubFactor_ = tilingData_->numTileDataSize;       // UB block size
    blocksPerRow_ = tilingData_->lastDimTileNum;    // Blocks per row
    maxCoreNum_ = tilingData_->lastDimNeedCore;     // Max core number used
    alignNum_ = tilingData_->keyParams3;            // Aligned N
    
    printf("[Init] blockIdx=%d, batchNum=%ld, sortAxisNum=%ld, blockFactor=%u, ubFactor=%u, blocksPerRow=%u, maxCoreNum=%u, alignNum=%u\n", 
           blockIdx_, batchNum_, sortAxisNum_, blockFactor_, ubFactor_, blocksPerRow_, maxCoreNum_, alignNum_);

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

    printf("[SortMergeBigBatch] blockIdx=%d, startBatch=%ld, endBatch=%ld, batchNum=%ld, sortAxisNum=%ld\n",
           blockIdx_, startBatch, endBatch, batchNum_, sortAxisNum_);
    printf("[SortMergeBigBatch] ubFactor=%u, blocksPerRow=%u, blockFactor=%u\n",
           ubFactor_, blocksPerRow_, blockFactor_);

    uint32_t alignUbFactor = (ubFactor_ + BLOCK_UB - 1) / BLOCK_UB * BLOCK_UB;
    // Sort API temp buffers need 8 bytes per element (same as sort struct format)
    uint32_t sortBufferSize = GetSortLen(alignUbFactor) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element

    printf("[SortMergeBigBatch] alignUbFactor=%u, sortBufferSize=%u\n",
           alignUbFactor, sortBufferSize);

    // ========== Phase 1: Sort each batch in UB ==========
    printf("[SortMergeBigBatch] Phase 1: Start Sort\n");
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

    printf("[SortMergeBigBatch] sortStructBufferSize=%u (8 bytes/elem for Sort output)\n", sortStructBufferSize);
    
    // Calculate Phase 1 UB usage for verification
    uint32_t phase1UbUsage = DOUBLE_BUFFER * alignUbFactor * sizeof(ValueType) +  // inQueueX_
                             sortBufferSize +  // concatTmpBuf_
                             sortBufferSize +  // sortTmpBuf_
                             sortStructBufferSize +  // sortedLocalTbuf_
                             alignUbFactor * sizeof(uint32_t);  // indexTmpBuf_
    printf("[SortMergeBigBatch] Phase 1 UB usage: %u bytes \n", phase1UbUsage);

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        SortSingleBatchInUb(inputXGm_, batchIdx * sortAxisNum_);
    }

    // Release Phase 1 UB resources
    pipe_->Reset();
    printf("[SortMergeBigBatch] Phase 1: Reset done\n");

    // ========== Phase 2: Merge sorted blocks ==========
    printf("[SortMergeBigBatch] Phase 2: Start Merge\n");
    // Initialize queues for Phase 2 (Merge)
    // Note: Cache data is in sort struct format (8 bytes/element)
    // Use two separate input queues for two-way merge, each holds one block
    uint32_t mergeInBlockSize = GetSortLen(ubFactor_) * SORT_STRUCT_SIZE_FP32;  // One block size
    // Max output per merge is 2 * ubFactor_ elements (when both blocks are full)
    uint32_t mergeOutBlockSize = GetSortLen(2 * ubFactor_) * SORT_STRUCT_SIZE_FP32;  // Max 8192 elements

    pipe_->InitBuffer(mergeInQueue0_, 1, mergeInBlockSize);  // For block 0
    pipe_->InitBuffer(mergeInQueue1_, 1, mergeInBlockSize);  // For block 1
    pipe_->InitBuffer(mergeOutQueue_, 1, mergeOutBlockSize);  // Merge output
    
    printf("[SortMergeBigBatch] mergeInBlockSize=%u, mergeOutBlockSize=%u (8 bytes/elem for MrgSort)\n", mergeInBlockSize, mergeOutBlockSize);
    uint32_t phase2UbUsage = 2 * mergeInBlockSize + mergeOutBlockSize;  // Two input + one output
    printf("[SortMergeBigBatch] Phase 2 UB usage: %u bytes \n", phase2UbUsage);

    uint32_t resultRegion = 0;
    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        resultRegion = MergeSingleBatch(batchIdx);
    }
    printf("[SortMergeBigBatch] Phase 2: Merge done, resultRegion=%u\n", resultRegion);

    // Release Phase 2 UB resources
    pipe_->Reset();
    printf("[SortMergeBigBatch] Phase 2: Reset done\n");

    // ========== Phase 3: Extract and copy output ==========
    printf("[SortMergeBigBatch] Phase 3: Start Extract\n");
    // Initialize queues for Phase 3 (Extract)
    // Phase 3 uses independent queues from Phase 2, can use DOUBLE_BUFFER for pipelining
    // Load sort struct from cache, extract value and index to separate buffers
    pipe_->InitBuffer(extractInQueue_, DOUBLE_BUFFER, mergeInBlockSize);  // Double buffer for loading
    pipe_->InitBuffer(outValueQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(ValueType));  // Extract value output
    pipe_->InitBuffer(outIdxQueue_, DOUBLE_BUFFER, alignUbFactor * sizeof(uint32_t));  // Extract index output (uint32_t)
    // For int64 index output, need separate queue for Cast result
    uint32_t idxInt64BufferSize = 0;
    if constexpr (IsSameType<int64_t, IndexType>::value) {
        idxInt64BufferSize = DOUBLE_BUFFER * alignUbFactor * sizeof(int64_t);
        pipe_->InitBuffer(outIdxInt64Queue_, DOUBLE_BUFFER, alignUbFactor * sizeof(int64_t));
    }
    
    uint32_t phase3UbUsage = DOUBLE_BUFFER * mergeInBlockSize +  // extractInQueue_ with DOUBLE_BUFFER
                             DOUBLE_BUFFER * alignUbFactor * sizeof(ValueType) +
                             DOUBLE_BUFFER * alignUbFactor * sizeof(uint32_t) +
                             idxInt64BufferSize;
    printf("[SortMergeBigBatch] Phase 3 UB usage: %u bytes \n", phase3UbUsage);

    for (int64_t batchIdx = startBatch; batchIdx < endBatch; batchIdx++) {
        ExtractAndCopyOut(batchIdx, resultRegion);
    }
    printf("[SortMergeBigBatch] Phase 3: Extract done\n");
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

    printf("[SortBlockToStruct] baseOffset=%u, actualElem=%u, alignSize=%u, sortRepeatTimes=%u\n",
           baseOffset, actualElem, alignSize, sortRepeatTimes);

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

    printf("[CopyOutToCache] batchIdx=%ld, blockId=%u, actualElem=%u, cacheOffset=%ld\n",
           batchIdx, blockId, actualElem, cacheOffset);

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
    
    printf("[CopyOutToCache] copyLen=%u, blockSize=%u bytes\n", copyLen, copyLen * SORT_STRUCT_SIZE_FP32);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline uint32_t SortMergeBigBatch<ValueType, IndexType, isDescend>::MergeSingleBatch(int64_t batchIdx)
{
    printf("[MergeSingleBatch] batchIdx=%ld start\n", batchIdx);
    // Iterative two-way merge until only one block remains
    uint32_t numBlocks = blocksPerRow_;
    uint32_t srcBlockElemCount = ubFactor_;  // Elements per block

    // Calculate cache base offset for this batch
    int64_t batchOffsetInCore = batchIdx - blockIdx_ * blockFactor_;
    uint32_t batchSortLen = GetSortLen(alignNum_);
    printf("[MergeSingleBatch] batchIdx=%ld, numBlocks=%u, batchSortLen=%u, batchOffsetInCore=%ld\n",
           batchIdx, numBlocks, batchSortLen, batchOffsetInCore);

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
        printf("[MergeSingleBatch] batchIdx=%ld mergeRounds=%u, numBlocks=%u, pingPongFlag=%u\n",
               batchIdx, mergeRounds, numBlocks, pingPongFlag);
        uint32_t newNumBlocks = 0;
        uint32_t newBlockOffsets[MAX_BLOCKS_PER_ROW];
        uint32_t newBlockSizes[MAX_BLOCKS_PER_ROW];
        uint32_t cumulativeOffset = 0;  // Track cumulative offset for new blocks

        for (uint32_t i = 0; i < numBlocks; i += 2) {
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
                DoIncrementalMerge(srcRegionOffset, cacheBatchOffset, srcOffset0, srcOffset1,
                                  dstOffsetBase + cumulativeOffset,
                                  elemCount0, elemCount1);

                // Record new block info
                newBlockOffsets[newNumBlocks] = cumulativeOffset;
                newBlockSizes[newNumBlocks] = elemCount0 + elemCount1;
                cumulativeOffset += GetSortLen(elemCount0 + elemCount1);
                newNumBlocks++;
            } else {
                // Odd block, just copy to destination
                uint32_t elemCount = blockSizes[i];
                if (elemCount > 0) {
                    LocalTensor<ValueType> srcLocal = mergeInQueue0_.AllocTensor<ValueType>();

                    // Calculate source block absolute offset
                    int64_t srcRegionOffset = (pingPongFlag == 0) ? 0 : batchSortLen;
                    int64_t cacheBatchOffset = batchOffsetInCore * batchSortLen * 2;
                    int64_t srcOffset = cacheBatchOffset + srcRegionOffset + blockOffsets[i];

                    LoadBlockToUbByOffset(srcLocal, srcOffset, elemCount);
                    mergeInQueue0_.EnQue(srcLocal);

                    // Target is in opposite region of source
                    int64_t dstRegionOffset = (pingPongFlag == 0) ? batchSortLen : 0;
                    int64_t dstOffset = cacheBatchOffset + dstRegionOffset + cumulativeOffset;

                    srcLocal = mergeInQueue0_.DeQue<ValueType>();
                    DataCopyExtParams copyParams;
                    copyParams.blockCount = 1;
                    copyParams.blockLen = GetSortLen(elemCount) * SORT_STRUCT_SIZE_FP32;
                    copyParams.srcStride = 0;
                    copyParams.dstStride = 0;
                    DataCopyPad(cacheGm_[dstOffset].template ReinterpretCast<ValueType>(), srcLocal, copyParams);

                    mergeInQueue0_.FreeTensor(srcLocal);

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
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::DoIncrementalMerge(
    int64_t srcRegionOffset, int64_t cacheBatchOffset,
    uint32_t srcOffset0, uint32_t srcOffset1, int64_t dstOffsetBase,
    uint32_t totalElem0, uint32_t totalElem1)
{
    printf("[DoIncrementalMerge] START: totalElem0=%u, totalElem1=%u, dstOffsetBase=%ld\n",
           totalElem0, totalElem1, dstOffsetBase);
    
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
        printf("[DoIncrementalMerge] ========== Iteration %u ==========\n", iteration);
        printf("[DoIncrementalMerge] remain0=%u, remain1=%u, gmOffset0=%u, gmOffset1=%u, dstOffset=%u\n",
               remain0, remain1, gmOffset0, gmOffset1, dstCumulativeOffset);
        
        // Both lists have data - perform two-way merge
        LocalTensor<ValueType> src0Local = mergeInQueue0_.AllocTensor<ValueType>();
        LocalTensor<ValueType> src1Local = mergeInQueue1_.AllocTensor<ValueType>();

        // Load data from GM to UB
        uint32_t loadCount0 = (remain0 > maxPerList) ? maxPerList : remain0;
        uint32_t loadCount1 = (remain1 > maxPerList) ? maxPerList : remain1;

        LoadBlockToUbByOffset(src0Local,
            cacheBatchOffset + srcRegionOffset + srcOffset0 + gmOffset0, loadCount0);
        LoadBlockToUbByOffset(src1Local,
            cacheBatchOffset + srcRegionOffset + srcOffset1 + gmOffset1, loadCount1);
        
        printf("[DoIncrementalMerge] loadCount0=%u, loadCount1=%u\n", loadCount0, loadCount1);
        
        // Print input data (first 16 and last 16)
        printf("[DoIncrementalMerge] INPUT src0:\n");
        PrintSortStruct(src0Local, loadCount0);
        printf("[DoIncrementalMerge] INPUT src1:\n");
        PrintSortStruct(src1Local, loadCount1);

        // Prepare MrgSort parameters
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

        // Write merged output
        uint32_t mergedCount = listSortedNums[0] + listSortedNums[1];

        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = GetSortLen(mergedCount) * SORT_STRUCT_SIZE_FP32;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstOffsetBase + dstCumulativeOffset].template ReinterpretCast<ValueType>(),
                   dstLocal, copyParams);

        // Update offsets and remaining counts
        gmOffset0 += GetSortLen(listSortedNums[0]);
        gmOffset1 += GetSortLen(listSortedNums[1]);
        remain0 -= listSortedNums[0];
        remain1 -= listSortedNums[1];
        dstCumulativeOffset += GetSortLen(mergedCount);

        printf("[MrgSort] load=[%u,%u], consumed=[%u,%u], merged=%u, remain=[%u,%u]\n",
               loadCount0, loadCount1, listSortedNums[0], listSortedNums[1], mergedCount, remain0, remain1);
        
        // Print first 8 elements of output
        printf("[DoIncrementalMerge] OUTPUT dst:\n");
        PrintSortStruct(dstLocal, mergedCount);

        mergeInQueue0_.FreeTensor(src0Local);
        mergeInQueue1_.FreeTensor(src1Local);
        iteration++;
    }

    // Handle remaining data in list 0 (list 1 exhausted)
    printf("[DoIncrementalMerge] Copy remaining list0: remain0=%u\n", remain0);
    while (remain0 > 0) {
        uint32_t loadCount = (remain0 > maxPerList) ? maxPerList : remain0;

        LocalTensor<ValueType> srcLocal = mergeInQueue0_.AllocTensor<ValueType>();
        LoadBlockToUbByOffset(srcLocal,
            cacheBatchOffset + srcRegionOffset + srcOffset0 + gmOffset0, loadCount);
        
        printf("[DoIncrementalMerge] COPY LIST0: loadCount=%u, gmOffset0=%u, dstOffset=%u\n",
               loadCount, gmOffset0, dstCumulativeOffset);
        printf("[DoIncrementalMerge] COPY LIST0 data:\n");
        PrintSortStruct(srcLocal, loadCount);

        // Direct copy without merge (single list)
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = GetSortLen(loadCount) * SORT_STRUCT_SIZE_FP32;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstOffsetBase + dstCumulativeOffset].template ReinterpretCast<ValueType>(),
                   srcLocal, copyParams);
        
        printf("[DoIncrementalMerge] COPY LIST0 done: copied to dstOffset=%u\n", dstCumulativeOffset);

        gmOffset0 += GetSortLen(loadCount);
        remain0 -= loadCount;
        dstCumulativeOffset += GetSortLen(loadCount);

        mergeInQueue0_.FreeTensor(srcLocal);
    }

    // Handle remaining data in list 1 (list 0 exhausted)
    printf("[DoIncrementalMerge] Copy remaining list1: remain1=%u\n", remain1);
    while (remain1 > 0) {
        uint32_t loadCount = (remain1 > maxPerList) ? maxPerList : remain1;

        LocalTensor<ValueType> srcLocal = mergeInQueue1_.AllocTensor<ValueType>();
        LoadBlockToUbByOffset(srcLocal,
            cacheBatchOffset + srcRegionOffset + srcOffset1 + gmOffset1, loadCount);
        
        printf("[DoIncrementalMerge] COPY LIST1: loadCount=%u, gmOffset1=%u, dstOffset=%u\n",
               loadCount, gmOffset1, dstCumulativeOffset);
        printf("[DoIncrementalMerge] COPY LIST1 data:\n");
        PrintSortStruct(srcLocal, loadCount);

        // Direct copy without merge (single list)
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = GetSortLen(loadCount) * SORT_STRUCT_SIZE_FP32;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(cacheGm_[dstOffsetBase + dstCumulativeOffset].template ReinterpretCast<ValueType>(),
                   srcLocal, copyParams);
        
        printf("[DoIncrementalMerge] COPY LIST1 done: copied to dstOffset=%u\n", dstCumulativeOffset);

        gmOffset1 += GetSortLen(loadCount);
        remain1 -= loadCount;
        dstCumulativeOffset += GetSortLen(loadCount);

        mergeInQueue1_.FreeTensor(srcLocal);
    }

    mergeOutQueue_.FreeTensor(dstLocal);
    printf("[DoIncrementalMerge] DONE: dstCumulativeOffset=%u\n", dstCumulativeOffset);
}

template <typename ValueType, typename IndexType, bool isDescend>
__aicore__ inline void SortMergeBigBatch<ValueType, IndexType, isDescend>::ExtractAndCopyOut(int64_t batchIdx, uint32_t resultRegion)
{
    printf("[ExtractAndCopyOut] batchIdx=%ld start, resultRegion=%u\n", batchIdx, resultRegion);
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

    printf("[ExtractAndCopyOut] batchIdx=%ld, batchOffsetInCore=%ld, batchSortLen=%u, cacheBatchOffset=%ld\n",
           batchIdx, batchOffsetInCore, batchSortLen, cacheBatchOffset);

    while (elemProcessed < totalElem) {
        uint32_t elemCount = (elemProcessed + ubFactor_ <= totalElem) ?
                             ubFactor_ : (totalElem - elemProcessed);

        // Load from cache (sort struct format, 8 bytes/element)
        // Data is stored continuously after merge
        LocalTensor<ValueType> cacheLocal = extractInQueue_.AllocTensor<ValueType>();
        int64_t currentCacheOffset = cacheBatchOffset + cacheOffset;

        printf("[ExtractAndCopyOut] elemProcessed=%u, elemCount=%u, currentCacheOffset=%ld\n",
               elemProcessed, elemCount, currentCacheOffset);

        // Cache stores sort struct format (8 bytes/element)
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = GetSortLen(elemCount) * SORT_STRUCT_SIZE_FP32;  // 8 bytes per element
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<ValueType> padParams{false, 0, 0, 0};
        DataCopyPad(cacheLocal, cacheGm_[currentCacheOffset].template ReinterpretCast<ValueType>(), copyParams, padParams);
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
        printf("[ExtractAndCopyOut] Extracted value:\n");
        PrintTensor(valueLocal, elemCount);
        printf("[ExtractAndCopyOut] Extracted index:\n");
        PrintTensor(indexLocal, elemCount);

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
