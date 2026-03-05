/**
 * Debug helper functions for sort_merge_big_batch.h
 * Archive file - contains printf-based debugging utilities
 * 
 * To use: copy these functions back into sort_merge_big_batch.h
 */

#ifndef SORT_MERGE_BIG_BATCH_DEBUG_H
#define SORT_MERGE_BIG_BATCH_DEBUG_H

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

// Helper function to print sort struct format (value + index interleaved, 8 bytes per pair)
// Sort struct layout: [float value, uint32_t index] = 8 bytes per element
// Note: Tool auto-adds newline after EACH printf, so print one line in a single call
__aicore__ inline void PrintSortStruct(LocalTensor<ValueType> tensor, uint32_t pairCount) {
    PrintSortStructHeadTail(tensor, pairCount, 16);  // Default: print first 16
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

// Example printf statements to add in Process():
/*
printf("[Init] blockIdx=%d, batchNum=%ld, sortAxisNum=%ld, blockFactor=%u, ubFactor=%u, blocksPerRow=%u, maxCoreNum=%u, alignNum=%u\n", 
       blockIdx_, batchNum_, sortAxisNum_, blockFactor_, ubFactor_, blocksPerRow_, maxCoreNum_, alignNum_);

printf("[SortMergeBigBatch] blockIdx=%d, startBatch=%ld, endBatch=%ld, batchNum=%ld, sortAxisNum=%ld\n",
       blockIdx_, startBatch, endBatch, batchNum_, sortAxisNum_);
printf("[SortMergeBigBatch] ubFactor=%u, blocksPerRow=%u, blockFactor=%u\n",
       ubFactor_, blocksPerRow_, blockFactor_);
printf("[SortMergeBigBatch] ubFactor_=%u, sortBufferSize=%u\n",
       ubFactor_, sortBufferSize);
printf("[SortMergeBigBatch] Phase 1: Start Sort\n");
printf("[SortMergeBigBatch] sortStructBufferSize=%u (8 bytes/elem for Sort output)\n", sortStructBufferSize);
printf("[SortMergeBigBatch] Phase 1 UB usage: %u bytes \n", phase1UbUsage);
printf("[SortMergeBigBatch] Phase 1: Reset done\n");
printf("[SortMergeBigBatch] Phase 2: Start Merge\n");
printf("[SortMergeBigBatch] mergeInBlockSize=%u, mergeOutBlockSize=%u (8 bytes/elem for MrgSort)\n", mergeInBlockSize, mergeOutBlockSize);
printf("[SortMergeBigBatch] Phase 2 UB usage: %u bytes \n", phase2UbUsage);
printf("[SortMergeBigBatch] Phase 2: Merge done, resultRegion=%u\n", resultRegion);
printf("[SortMergeBigBatch] Phase 2: Reset done\n");
printf("[SortMergeBigBatch] Phase 3: Start Extract\n");
printf("[SortMergeBigBatch] Phase 3 UB usage: %u bytes \n", phase3UbUsage);
printf("[SortMergeBigBatch] Phase 3: Extract done\n");
*/

// Example printf in SortBlockToStruct:
/*
printf("[SortBlockToStruct] baseOffset=%u, actualElem=%u, alignSize=%u, sortRepeatTimes=%u\n",
       baseOffset, actualElem, alignSize, sortRepeatTimes);
*/

// Example printf in CopyOutToCache:
/*
printf("[CopyOutToCache] batchIdx=%ld, blockId=%u, actualElem=%u, cacheOffset=%ld\n",
       batchIdx, blockId, actualElem, cacheOffset);
printf("[CopyOutToCache] copyLen=%u, blockSize=%u bytes\n", copyLen, copyLen * SORT_STRUCT_SIZE_FP32);
*/

// Example printf in MergeSingleBatch:
/*
printf("[MergeSingleBatch] batchIdx=%ld start\n", batchIdx);
printf("[MergeSingleBatch] batchIdx=%ld, numBlocks=%u, batchSortLen=%u, batchOffsetInCore=%ld\n",
       batchIdx, numBlocks, batchSortLen, batchOffsetInCore);
printf("[MergeSingleBatch] batchIdx=%ld mergeRounds=%u, numBlocks=%u, pingPongFlag=%u\n",
       batchIdx, mergeRounds, numBlocks, pingPongFlag);
*/

// Example printf in DoIncrementalMerge:
/*
printf("[DoIncrementalMerge] START: totalElem0=%u, totalElem1=%u, dstOffsetBase=%ld\n",
       totalElem0, totalElem1, dstOffsetBase);
printf("[DoIncrementalMerge] ========== Iteration %u ==========\n", iteration);
printf("[DoIncrementalMerge] remain0=%u, remain1=%u, gmOffset0=%u, gmOffset1=%u, dstOffset=%u\n",
       remain0, remain1, gmOffset0, gmOffset1, dstCumulativeOffset);
printf("[DoIncrementalMerge] loadCount0=%u, loadCount1=%u\n", loadCount0, loadCount1);
printf("[DoIncrementalMerge] INPUT src0:\n");
PrintSortStruct(src0Local, loadCount0);
printf("[DoIncrementalMerge] INPUT src1:\n");
PrintSortStruct(src1Local, loadCount1);
printf("[MrgSort] load=[%u,%u], consumed=[%u,%u], merged=%u, remain=[%u,%u]\n",
       loadCount0, loadCount1, listSortedNums[0], listSortedNums[1], mergedCount, remain0, remain1);
printf("[DoIncrementalMerge] OUTPUT dst:\n");
PrintSortStruct(dstLocal, mergedCount);
printf("[DoIncrementalMerge] Copy remaining list0: remain0=%u\n", remain0);
printf("[DoIncrementalMerge] COPY LIST0: loadCount=%u, gmOffset0=%u, dstOffset=%u\n",
       loadCount, gmOffset0, dstCumulativeOffset);
printf("[DoIncrementalMerge] COPY LIST0 data:\n");
PrintSortStruct(srcLocal, loadCount);
printf("[DoIncrementalMerge] COPY LIST0 done: copied to dstOffset=%u\n", dstCumulativeOffset);
printf("[DoIncrementalMerge] Copy remaining list1: remain1=%u\n", remain1);
printf("[DoIncrementalMerge] COPY LIST1: loadCount=%u, gmOffset1=%u, dstOffset=%u\n",
       loadCount, gmOffset1, dstCumulativeOffset);
printf("[DoIncrementalMerge] COPY LIST1 data:\n");
PrintSortStruct(srcLocal, loadCount);
printf("[DoIncrementalMerge] COPY LIST1 done: copied to dstOffset=%u\n", dstCumulativeOffset);
printf("[DoIncrementalMerge] DONE: dstCumulativeOffset=%u\n", dstCumulativeOffset);
*/

// Example printf in ExtractAndCopyOut:
/*
printf("[ExtractAndCopyOut] batchIdx=%ld start, resultRegion=%u\n", batchIdx, resultRegion);
printf("[ExtractAndCopyOut] batchIdx=%ld, batchOffsetInCore=%ld, batchSortLen=%u, cacheBatchOffset=%ld\n",
       batchIdx, batchOffsetInCore, batchSortLen, cacheBatchOffset);
printf("[ExtractAndCopyOut] elemProcessed=%u, elemCount=%u, currentCacheOffset=%ld\n",
       elemProcessed, elemCount, currentCacheOffset);
printf("[ExtractAndCopyOut] Extracted value:\n");
PrintTensor(valueLocal, elemCount);
printf("[ExtractAndCopyOut] Extracted index:\n");
PrintTensor(indexLocal, elemCount);
*/

#endif // SORT_MERGE_BIG_BATCH_DEBUG_H
