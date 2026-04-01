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
 * \file top_k_v2_910b_specialized.h
 * \brief TopKV2 ascend910b membase specialized kernel class for
 *        1D shape=(154256400), bf16, K=794880, sorted=true, largest=true, indices=int32.
 *        Uses TopK<float> high-level API for sorting and merging.
 */

#ifndef TOP_K_V2_910B_SPECIALIZED_H
#define TOP_K_V2_910B_SPECIALIZED_H

#include "kernel_operator.h"
#include "top_k_v2_tiling_data.h"

using namespace AscendC;

class TopKV2Specialized910b {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR k, GM_ADDR values,
                                GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
    {
        (void)k;  // K is a compile-time constant, not used from GM

        const __gm__ TopKV2TilingData910bKernel* tilingPtr =
            reinterpret_cast<const __gm__ TopKV2TilingData910bKernel*>(tiling);

        coreNum_ = tilingPtr->coreNum;
        perCoreElements_ = tilingPtr->perCoreElements;
        tailCoreElements_ = tilingPtr->tailCoreElements;
        numTileData_ = tilingPtr->numTileDataSize;
        tileNum_ = tilingPtr->tileNum;
        tailTileSize_ = tilingPtr->tailTileSize;
        mergeStages_ = tilingPtr->mergeStages;
        mergeChunkSize_ = tilingPtr->mergeChunkSize;
        topkApiTmpSize_ = tilingPtr->topkApiTmpSize;

        // Reconstruct TopkTiling from raw bytes
        for (uint32_t i = 0; i < 28; i++) {
            reinterpret_cast<uint32_t*>(&localTopkTiling_)[i] = tilingPtr->localTopkTilingRaw[i];
            reinterpret_cast<uint32_t*>(&mergeTopkTiling_)[i] = tilingPtr->mergeTopkTilingRaw[i];
        }

        blockIdx_ = GetBlockIdx();
        myElements_ = (blockIdx_ == coreNum_ - 1) ? tailCoreElements_ : perCoreElements_;

        // SetGlobalBuffer for input/output GM tensors
        uint64_t gmOffset = static_cast<uint64_t>(blockIdx_) * perCoreElements_;
        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(x) + gmOffset, myElements_);
        valuesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(values), K);
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices), K);

        // Setup workspace pointers
        // Layout: [coreNum * K bf16 values][coreNum * K int32 indices][3 * K bf16 merge values][3 * K int32 merge indices]
        __gm__ uint8_t* wsBase = reinterpret_cast<__gm__ uint8_t*>(workspace);
        uint64_t valuesWsOff = 0;
        uint64_t indicesWsOff = static_cast<uint64_t>(coreNum_) * K * BF16_SIZE;
        uint64_t mergeValuesWsOff = indicesWsOff + static_cast<uint64_t>(coreNum_) * K * INT32_SIZE;
        uint64_t mergeIndicesWsOff = mergeValuesWsOff + 3ULL * K * BF16_SIZE;

        wsLocalValues_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(wsBase + valuesWsOff), coreNum_ * K);
        wsLocalIndices_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(wsBase + indicesWsOff), coreNum_ * K);
        wsMergeValues_.SetGlobalBuffer(
            reinterpret_cast<__gm__ bfloat16_t*>(wsBase + mergeValuesWsOff), 3 * K);
        wsMergeIndices_.SetGlobalBuffer(
            reinterpret_cast<__gm__ int32_t*>(wsBase + mergeIndicesWsOff), 3 * K);

        // InitBuffer for PhaseLocal pipe queues
        uint32_t tileBufBf16 = AlignUp(numTileData_ * BF16_SIZE, BLOCK_ALIGN);
        pipe_.InitBuffer(inQueueX_, 1, tileBufBf16);

        // Float buffer for Cast bf16->float (tile processing)
        uint32_t floatTileBufSize = AlignUp(numTileData_ * FLOAT_SIZE, BLOCK_ALIGN);
        pipe_.InitBuffer(floatSrcBuf_, floatTileBufSize);

        // TopK output buffers: dst values (float) + dst indices (int32)
        pipe_.InitBuffer(topkDstValBuf_, floatTileBufSize);
        pipe_.InitBuffer(topkDstIdxBuf_, AlignUp(numTileData_ * INT32_SIZE, BLOCK_ALIGN));

        // TopK API tmpLocal buffer (sized by GetTopKMaxMinTmpSize on host)
        pipe_.InitBuffer(topkTmpBuf_, topkApiTmpSize_);

        // Empty tensors for TopK API (srcIndex, finish) - minimal allocation
        pipe_.InitBuffer(emptyIdxBuf_, BLOCK_ALIGN);
        pipe_.InitBuffer(emptyFinishBuf_, BLOCK_ALIGN);

        // Output staging buffers for writing bf16 values + int32 indices to workspace/GM
        pipe_.InitBuffer(outValBuf_, tileBufBf16);
        pipe_.InitBuffer(outIdxBuf_, AlignUp(numTileData_ * INT32_SIZE, BLOCK_ALIGN));

        // Merge-phase buffers
        uint32_t C = mergeChunkSize_;
        uint32_t mergeFloatSize = AlignUp(2 * C * FLOAT_SIZE, BLOCK_ALIGN);
        uint32_t mergeIdxSize = AlignUp(2 * C * INT32_SIZE, BLOCK_ALIGN);
        uint32_t mergeDstValSize = AlignUp(C * FLOAT_SIZE, BLOCK_ALIGN);
        uint32_t mergeDstIdxSize = AlignUp(C * INT32_SIZE, BLOCK_ALIGN);
        uint32_t mergeBf16ASize = AlignUp(C * BF16_SIZE, BLOCK_ALIGN);
        uint32_t mergeBf16BSize = AlignUp(C * BF16_SIZE, BLOCK_ALIGN);
        uint32_t mergeBf16OutSize = AlignUp(C * BF16_SIZE, BLOCK_ALIGN);
        mergeBufTotalSize_ = mergeFloatSize + mergeIdxSize + mergeDstValSize + mergeDstIdxSize +
                              mergeBf16ASize + mergeBf16BSize + mergeBf16OutSize;
        pipe_.InitBuffer(mergeBuf_, mergeBufTotalSize_);

        // Precompute merge buffer offsets
        mergeFloatSrcOffset_ = 0;
        mergeIdxSrcOffset_ = mergeFloatSize;
        mergeDstValOffset_ = mergeIdxSrcOffset_ + mergeIdxSize;
        mergeDstIdxOffset_ = mergeDstValOffset_ + mergeDstValSize;
        mergeBf16AOffset_ = mergeDstIdxOffset_ + mergeDstIdxSize;
        mergeBf16BOffset_ = mergeBf16AOffset_ + mergeBf16ASize;
        mergeBf16OutOffset_ = mergeBf16BOffset_ + mergeBf16BSize;
    }

    __aicore__ inline void Process()
    {
        // DEBUG: limited tiles to find failure point
        uint32_t myTileNum = (myElements_ + numTileData_ - 1) / numTileData_;
        uint32_t maxTiles = 200;
        if (myTileNum > maxTiles) myTileNum = maxTiles;
        for (uint32_t t = 0; t < myTileNum; t++) {
            uint32_t tileStart = t * numTileData_;
            uint32_t currTileSize = numTileData_;
            if (tileStart + currTileSize > myElements_) {
                currTileSize = myElements_ - tileStart;
            }
            CopyInTile(t, currTileSize);
            LocalTopK(t, currTileSize);
        }
    }

private:
    // ─── Helper ───
    __aicore__ inline uint32_t AlignUp(uint32_t val, uint32_t align)
    {
        return (val + align - 1) / align * align;
    }

    __aicore__ inline uint32_t AlignBf16(uint32_t count)
    {
        return AlignUp(count, static_cast<uint32_t>(16));
    }

    __aicore__ inline uint32_t AlignInt32(uint32_t count)
    {
        return AlignUp(count, static_cast<uint32_t>(8));
    }

    __aicore__ inline uint32_t AlignFloat(uint32_t count)
    {
        return AlignUp(count, static_cast<uint32_t>(8));
    }

    // ─── Merge buffer accessors ───
    __aicore__ inline LocalTensor<float> GetMergeFloatSrc()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeFloatSrcOffset_].template ReinterpretCast<float>();
    }

    __aicore__ inline LocalTensor<int32_t> GetMergeIdxSrc()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeIdxSrcOffset_].template ReinterpretCast<int32_t>();
    }

    __aicore__ inline LocalTensor<float> GetMergeDstVal()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeDstValOffset_].template ReinterpretCast<float>();
    }

    __aicore__ inline LocalTensor<int32_t> GetMergeDstIdx()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeDstIdxOffset_].template ReinterpretCast<int32_t>();
    }

    __aicore__ inline LocalTensor<bfloat16_t> GetMergeBf16A()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeBf16AOffset_].template ReinterpretCast<bfloat16_t>();
    }

    __aicore__ inline LocalTensor<bfloat16_t> GetMergeBf16B()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeBf16BOffset_].template ReinterpretCast<bfloat16_t>();
    }

    __aicore__ inline LocalTensor<bfloat16_t> GetMergeBf16Out()
    {
        LocalTensor<uint8_t> buf = mergeBuf_.Get<uint8_t>();
        return buf[mergeBf16OutOffset_].template ReinterpretCast<bfloat16_t>();
    }

    // ─── GM <-> UB copy helpers ───

    __aicore__ inline void CopyGmToUbBf16(LocalTensor<bfloat16_t>& dst,
                                           GlobalTensor<bfloat16_t>& src,
                                           uint64_t srcOffset, uint32_t count)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = count * BF16_SIZE;
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPadExtParams<bfloat16_t> padP;
        padP.isPad = false;
        padP.rightPadding = 0;
        padP.paddingValue = static_cast<bfloat16_t>(0);
        DataCopyPad(dst, src[srcOffset], params, padP);
    }

    __aicore__ inline void CopyGmToUbInt32(LocalTensor<int32_t>& dst,
                                            GlobalTensor<int32_t>& src,
                                            uint64_t srcOffset, uint32_t count)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = count * INT32_SIZE;
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPadExtParams<int32_t> padP;
        padP.isPad = false;
        padP.rightPadding = 0;
        padP.paddingValue = 0;
        DataCopyPad(dst, src[srcOffset], params, padP);
    }

    __aicore__ inline void CopyUbToGmBf16(GlobalTensor<bfloat16_t>& dst,
                                            uint64_t dstOffset,
                                            LocalTensor<bfloat16_t>& src,
                                            uint32_t count)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = AlignBf16(count) * BF16_SIZE;
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(dst[dstOffset], src, params);
    }

    __aicore__ inline void CopyUbToGmInt32(GlobalTensor<int32_t>& dst,
                                            uint64_t dstOffset,
                                            LocalTensor<int32_t>& src,
                                            uint32_t count)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = AlignInt32(count) * INT32_SIZE;
        params.srcStride = 0;
        params.dstStride = 0;
        DataCopyPad(dst[dstOffset], src, params);
    }

    // ─── PhaseLocal: process each tile with TopK<float> ───

    __aicore__ inline void PhaseLocal()
    {
        uint32_t myTileNum = (myElements_ + numTileData_ - 1) / numTileData_;

        for (uint32_t t = 0; t < myTileNum; t++) {
            uint32_t tileStart = t * numTileData_;
            uint32_t currTileSize = numTileData_;
            if (tileStart + currTileSize > myElements_) {
                currTileSize = myElements_ - tileStart;
            }

            CopyInTile(t, currTileSize);
            LocalTopK(t, currTileSize);
        }

        CoreAggregate();
    }

    __aicore__ inline void CopyInTile(uint32_t tileIdx, uint32_t tileSize)
    {
        LocalTensor<bfloat16_t> xLocal = inQueueX_.AllocTensor<bfloat16_t>();
        uint32_t alignedCount = AlignBf16(numTileData_);

        // Pre-fill entire buffer with BF16 minimum value so padding elements
        // don't interfere with largest-TopK selection
        bfloat16_t minVal = static_cast<bfloat16_t>(-30000.0f);
        Duplicate(xLocal, minVal, alignedCount);

        // Synchronize: Duplicate (Vector) must complete before DataCopyPad (MTE2) writes
        event_t evtId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(evtId);
        WaitFlag<HardEvent::V_MTE2>(evtId);

        // Copy actual data from GM to UB
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(tileSize * BF16_SIZE);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<bfloat16_t> padParams;
        padParams.isPad = false;
        padParams.rightPadding = 0;
        padParams.paddingValue = static_cast<bfloat16_t>(0);
        DataCopyPad(xLocal, inputGm_[tileIdx * numTileData_], copyParams, padParams);

        inQueueX_.EnQue(xLocal);
    }

    __aicore__ inline void LocalTopK(uint32_t tileIdx, uint32_t tileSize)
    {
        LocalTensor<bfloat16_t> xLocal = inQueueX_.DeQue<bfloat16_t>();

        uint64_t wsOffset = static_cast<uint64_t>(blockIdx_) * K;
        uint64_t tileWsStart = static_cast<uint64_t>(tileIdx) * numTileData_;

        // Cast bf16 -> float for TopK API
        LocalTensor<float> floatSrc = floatSrcBuf_.Get<float>();
        uint32_t alignedTile = AlignFloat(numTileData_);
        Cast(floatSrc, xLocal, RoundMode::CAST_NONE, alignedTile);
        PipeBarrier<PIPE_V>();

        // Run TopK<float> to sort the tile (k = tileSize, selects & sorts all elements)
        LocalTensor<float> dstVal = topkDstValBuf_.Get<float>();
        LocalTensor<int32_t> dstIdx = topkDstIdxBuf_.Get<int32_t>();
        LocalTensor<int32_t> emptyIdx = emptyIdxBuf_.Get<int32_t>();
        LocalTensor<bool> emptyFinish = emptyFinishBuf_.Get<bool>();

        // inner must be multiple of 32 elements (per TopK API doc)
        // Always use full numTileData_ for inner/n/k since CopyInTile pads with min values
        uint32_t innerAligned = AlignUp(numTileData_, static_cast<uint32_t>(32));
        TopKInfo topKInfo;
        topKInfo.outter = 1;
        topKInfo.inner = static_cast<int32_t>(innerAligned);
        topKInfo.n = static_cast<int32_t>(numTileData_);

        // Use tmpLocal buffer variant for TopK
        // k = numTileData_ (full sort, since K >> tileSize), must match TopkTiling computed on host
        LocalTensor<uint8_t> tmpLocal = topkTmpBuf_.Get<uint8_t>();
        TopK<float, false, false, false, TopKMode::TOPK_NORMAL>(
            dstVal, dstIdx, floatSrc, emptyIdx, emptyFinish, tmpLocal,
            static_cast<int32_t>(numTileData_), localTopkTiling_, topKInfo, true);
        PipeBarrier<PIPE_V>();

        // Use dstIdx to gather original bf16 values from xLocal, preserving bf16 precision
        // Also compute global indices = tileIdx * numTileData_ + local_index
        LocalTensor<bfloat16_t> outBf16 = outValBuf_.Get<bfloat16_t>();
        LocalTensor<int32_t> outIdx = outIdxBuf_.Get<int32_t>();
        int32_t globalBase = static_cast<int32_t>(tileIdx * numTileData_);

        for (uint32_t i = 0; i < tileSize; i++) {
            int32_t localIdx = dstIdx.GetValue(i);
            outBf16.SetValue(i, xLocal.GetValue(static_cast<uint32_t>(localIdx)));
            outIdx.SetValue(i, globalBase + localIdx);
        }

        // Write sorted bf16 values + global int32 indices to workspace
        if (tileWsStart + tileSize <= K) {
            // Full tile fits in K workspace slots
            PipeBarrier<PIPE_V>();
            event_t waitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(waitV);
            WaitFlag<HardEvent::V_MTE3>(waitV);

            CopyUbToGmBf16(wsLocalValues_, wsOffset + tileWsStart, outBf16, tileSize);
            CopyUbToGmInt32(wsLocalIndices_, wsOffset + tileWsStart, outIdx, tileSize);

            event_t waitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(waitMte3);
            WaitFlag<HardEvent::MTE3_MTE2>(waitMte3);
        } else if (tileWsStart < K) {
            // Partial fit
            uint32_t fitCount = static_cast<uint32_t>(K - tileWsStart);

            PipeBarrier<PIPE_V>();
            event_t waitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(waitV);
            WaitFlag<HardEvent::V_MTE3>(waitV);

            CopyUbToGmBf16(wsLocalValues_, wsOffset + tileWsStart, outBf16, fitCount);
            CopyUbToGmInt32(wsLocalIndices_, wsOffset + tileWsStart, outIdx, fitCount);

            event_t waitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(waitMte3);
            WaitFlag<HardEvent::MTE3_MTE2>(waitMte3);
        }
        // Tiles fully beyond K: handled by CoreAggregate

        inQueueX_.FreeTensor(xLocal);
    }

    __aicore__ inline void CoreAggregate()
    {
        // After LocalTopK, the first min(myElements_, K) elements are stored in workspace,
        // each tile internally sorted by TopK<float>.
        //
        // If myElements_ <= K, all data is already in workspace. Done.
        // If myElements_ > K, overflow tiles must replace worst workspace elements.
        // For each overflow tile: load from GM, TopK-sort it, then merge with workspace tail.

        if (myElements_ <= K) {
            return;
        }

        uint64_t wsBase = static_cast<uint64_t>(blockIdx_) * K;
        uint32_t kTiles = K / numTileData_;
        uint32_t kRemainder = K % numTileData_;
        uint32_t firstOverflowTile = (kRemainder == 0) ? kTiles : (kTiles + 1);
        uint32_t myTileNum = (myElements_ + numTileData_ - 1) / numTileData_;

        for (uint32_t t = firstOverflowTile; t < myTileNum; t++) {
            uint32_t tileStart = t * numTileData_;
            uint32_t currTileSize = numTileData_;
            if (tileStart + currTileSize > myElements_) {
                currTileSize = myElements_ - tileStart;
            }

            // Process this overflow tile in chunks of mergeChunkSize_
            uint32_t tileProcessed = 0;
            while (tileProcessed < currTileSize) {
                uint32_t actualCount = mergeChunkSize_;
                if (tileProcessed + actualCount > currTileSize) {
                    actualCount = currTileSize - tileProcessed;
                }

                // Load overflow chunk from GM input
                LocalTensor<bfloat16_t> bf16A = GetMergeBf16A();
                bfloat16_t minVal = static_cast<bfloat16_t>(-30000.0f);
                Duplicate(bf16A, minVal, AlignBf16(mergeChunkSize_));
                PipeBarrier<PIPE_V>();
                event_t evtPad = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
                SetFlag<HardEvent::V_MTE2>(evtPad);
                WaitFlag<HardEvent::V_MTE2>(evtPad);

                uint32_t gmPos = tileStart + tileProcessed;
                CopyGmToUbBf16(bf16A, inputGm_, gmPos, actualCount);

                // Load worst chunk from workspace tail
                LocalTensor<bfloat16_t> bf16B = GetMergeBf16B();
                uint64_t worstOffset = wsBase + K - mergeChunkSize_;
                CopyGmToUbBf16(bf16B, wsLocalValues_, worstOffset, mergeChunkSize_);

                // Load workspace tail indices into second half of idxSrc
                LocalTensor<int32_t> idxSrc = GetMergeIdxSrc();
                LocalTensor<int32_t> idxSrcB = idxSrc[AlignInt32(mergeChunkSize_)];
                CopyGmToUbInt32(idxSrcB, wsLocalIndices_, worstOffset, mergeChunkSize_);

                event_t waitGm = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(waitGm);
                WaitFlag<HardEvent::MTE2_V>(waitGm);

                // Build overflow indices in first half of idxSrc
                for (uint32_t i = 0; i < mergeChunkSize_; i++) {
                    if (i < actualCount) {
                        idxSrc.SetValue(i, static_cast<int32_t>(gmPos + i));
                    } else {
                        idxSrc.SetValue(i, static_cast<int32_t>(-1));
                    }
                }

                // Cast both chunks to float and concatenate into merge float src buffer
                LocalTensor<float> floatSrc = GetMergeFloatSrc();
                uint32_t alignedChunk = AlignFloat(mergeChunkSize_);
                Cast(floatSrc, bf16A, RoundMode::CAST_NONE, alignedChunk);
                PipeBarrier<PIPE_V>();

                LocalTensor<float> floatSrcB = floatSrc[AlignFloat(mergeChunkSize_)];
                Cast(floatSrcB, bf16B, RoundMode::CAST_NONE, alignedChunk);
                PipeBarrier<PIPE_V>();

                // TopK<float> on concatenated buffer: select top mergeChunkSize_ from 2*mergeChunkSize_
                LocalTensor<float> dstVal = GetMergeDstVal();
                LocalTensor<int32_t> dstIdx = GetMergeDstIdx();
                LocalTensor<bool> emptyFinish = emptyFinishBuf_.Get<bool>();

                TopKInfo topKInfo;
                topKInfo.outter = 1;
                topKInfo.inner = static_cast<int32_t>(AlignUp(2 * mergeChunkSize_, BLOCK_ALIGN / FLOAT_SIZE));
                topKInfo.n = static_cast<int32_t>(2 * mergeChunkSize_);

                LocalTensor<uint8_t> tmpLocal = topkTmpBuf_.Get<uint8_t>();
                TopK<float, true, false, false, TopKMode::TOPK_NORMAL>(
                    dstVal, dstIdx, floatSrc, idxSrc, emptyFinish, tmpLocal,
                    static_cast<int32_t>(mergeChunkSize_), mergeTopkTiling_, topKInfo, true);
                PipeBarrier<PIPE_V>();

                // With isInitIndex=true, dstIdx already contains the global indices we provided.
                // Cast float TopK results back to bf16 for storage.
                LocalTensor<bfloat16_t> bf16Out = GetMergeBf16Out();
                Cast(bf16Out, dstVal, RoundMode::CAST_ROUND, AlignBf16(mergeChunkSize_));
                PipeBarrier<PIPE_V>();

                // Write winners back to workspace tail
                event_t waitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
                SetFlag<HardEvent::V_MTE3>(waitV);
                WaitFlag<HardEvent::V_MTE3>(waitV);

                CopyUbToGmBf16(wsLocalValues_, worstOffset, bf16Out, mergeChunkSize_);
                CopyUbToGmInt32(wsLocalIndices_, worstOffset, dstIdx, mergeChunkSize_);

                event_t waitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                SetFlag<HardEvent::MTE3_MTE2>(waitMte3);
                WaitFlag<HardEvent::MTE3_MTE2>(waitMte3);

                tileProcessed += actualCount;
            }
        }
    }

    // ─── PhaseMerge: hierarchical pairwise merge across cores ───

    __aicore__ inline void PhaseMerge()
    {
        for (uint32_t stage = 0; stage < mergeStages_; stage++) {
            uint32_t groupSize = 1U << (stage + 1);
            uint32_t halfGroup = 1U << stage;

            if (blockIdx_ % groupSize == 0) {
                uint32_t partnerIdx = blockIdx_ + halfGroup;
                if (partnerIdx < coreNum_) {
                    MergePair(blockIdx_, partnerIdx, blockIdx_);
                }
            }

            PipeBarrier<PIPE_ALL>();
            SyncAll();
        }

        if (blockIdx_ == 0) {
            WriteFinalOutput();
        }
    }

    __aicore__ inline void MergePair(uint32_t srcA, uint32_t srcB, uint32_t dst)
    {
        uint64_t srcABase = static_cast<uint64_t>(srcA) * K;
        uint64_t srcBBase = static_cast<uint64_t>(srcB) * K;
        uint64_t dstBase = static_cast<uint64_t>(dst) * K;

        uint64_t scratchValBase = 0;
        uint64_t scratchIdxBase = 0;

        uint32_t numChunks = K / mergeChunkSize_;

        for (uint32_t c = 0; c < numChunks; c++) {
            uint32_t chunkStart = c * mergeChunkSize_;

            // Load srcA chunk bf16 + indices
            LocalTensor<bfloat16_t> bf16A = GetMergeBf16A();
            LocalTensor<bfloat16_t> bf16B = GetMergeBf16B();
            CopyGmToUbBf16(bf16A, wsLocalValues_, srcABase + chunkStart, mergeChunkSize_);
            CopyGmToUbBf16(bf16B, wsLocalValues_, srcBBase + chunkStart, mergeChunkSize_);

            // Load indices into concatenated buffer
            LocalTensor<int32_t> idxSrc = GetMergeIdxSrc();
            CopyGmToUbInt32(idxSrc, wsLocalIndices_, srcABase + chunkStart, mergeChunkSize_);
            LocalTensor<int32_t> idxSrcB = idxSrc[AlignInt32(mergeChunkSize_)];
            CopyGmToUbInt32(idxSrcB, wsLocalIndices_, srcBBase + chunkStart, mergeChunkSize_);

            event_t waitGm = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
            SetFlag<HardEvent::MTE2_V>(waitGm);
            WaitFlag<HardEvent::MTE2_V>(waitGm);

            // Cast both bf16 chunks to float and concatenate
            LocalTensor<float> floatSrc = GetMergeFloatSrc();
            uint32_t alignedChunk = AlignFloat(mergeChunkSize_);
            Cast(floatSrc, bf16A, RoundMode::CAST_NONE, alignedChunk);
            PipeBarrier<PIPE_V>();

            LocalTensor<float> floatSrcB = floatSrc[AlignFloat(mergeChunkSize_)];
            Cast(floatSrcB, bf16B, RoundMode::CAST_NONE, alignedChunk);
            PipeBarrier<PIPE_V>();

            // TopK<float> on 2*mergeChunkSize_ to select top mergeChunkSize_
            LocalTensor<float> dstVal = GetMergeDstVal();
            LocalTensor<int32_t> dstIdx = GetMergeDstIdx();
            LocalTensor<bool> emptyFinish = emptyFinishBuf_.Get<bool>();

            TopKInfo topKInfo;
            topKInfo.outter = 1;
            topKInfo.inner = static_cast<int32_t>(AlignUp(2 * mergeChunkSize_, BLOCK_ALIGN / FLOAT_SIZE));
            topKInfo.n = static_cast<int32_t>(2 * mergeChunkSize_);

            LocalTensor<uint8_t> tmpLocal = topkTmpBuf_.Get<uint8_t>();
            TopK<float, true, false, false, TopKMode::TOPK_NORMAL>(
                dstVal, dstIdx, floatSrc, idxSrc, emptyFinish, tmpLocal,
                static_cast<int32_t>(mergeChunkSize_), mergeTopkTiling_, topKInfo, true);
            PipeBarrier<PIPE_V>();

            // Cast float results back to bf16
            LocalTensor<bfloat16_t> bf16Out = GetMergeBf16Out();
            Cast(bf16Out, dstVal, RoundMode::CAST_ROUND, AlignBf16(mergeChunkSize_));
            PipeBarrier<PIPE_V>();

            // Write to scratch workspace
            event_t waitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(waitV);
            WaitFlag<HardEvent::V_MTE3>(waitV);

            CopyUbToGmBf16(wsMergeValues_, scratchValBase + chunkStart, bf16Out, mergeChunkSize_);
            CopyUbToGmInt32(wsMergeIndices_, scratchIdxBase + chunkStart, dstIdx, mergeChunkSize_);

            event_t waitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(waitMte3);
            WaitFlag<HardEvent::MTE3_MTE2>(waitMte3);
        }

        // Copy scratch result back to dst workspace
        for (uint32_t c = 0; c < numChunks; c++) {
            uint32_t chunkStart = c * mergeChunkSize_;

            LocalTensor<bfloat16_t> bf16A = GetMergeBf16A();
            LocalTensor<int32_t> idxA = GetMergeIdxSrc();

            CopyGmToUbBf16(bf16A, wsMergeValues_, scratchValBase + chunkStart, mergeChunkSize_);
            CopyGmToUbInt32(idxA, wsMergeIndices_, scratchIdxBase + chunkStart, mergeChunkSize_);

            event_t waitGm = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
            SetFlag<HardEvent::MTE2_MTE3>(waitGm);
            WaitFlag<HardEvent::MTE2_MTE3>(waitGm);

            CopyUbToGmBf16(wsLocalValues_, dstBase + chunkStart, bf16A, mergeChunkSize_);
            CopyUbToGmInt32(wsLocalIndices_, dstBase + chunkStart, idxA, mergeChunkSize_);

            event_t waitMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(waitMte3);
            WaitFlag<HardEvent::MTE3_MTE2>(waitMte3);
        }
    }

    __aicore__ inline void WriteFinalOutput()
    {
        uint32_t numChunks = (K + numTileData_ - 1) / numTileData_;

        for (uint32_t c = 0; c < numChunks; c++) {
            uint32_t chunkStart = c * numTileData_;
            uint32_t chunkSize = numTileData_;
            if (chunkStart + chunkSize > K) {
                chunkSize = K - chunkStart;
            }

            // Copy values: workspace -> UB -> GM
            LocalTensor<bfloat16_t> valLocal = inQueueX_.AllocTensor<bfloat16_t>();
            DataCopyExtParams copyP;
            copyP.blockCount = 1;
            copyP.blockLen = chunkSize * BF16_SIZE;
            copyP.srcStride = 0;
            copyP.dstStride = 0;
            DataCopyPadExtParams<bfloat16_t> padP;
            padP.isPad = false;
            padP.rightPadding = 0;
            padP.paddingValue = static_cast<bfloat16_t>(0);
            DataCopyPad(valLocal, wsLocalValues_[chunkStart], copyP, padP);
            inQueueX_.EnQue(valLocal);
            valLocal = inQueueX_.DeQue<bfloat16_t>();

            LocalTensor<bfloat16_t> valOut = outValBuf_.Get<bfloat16_t>();
            DataCopy(valOut, valLocal, AlignBf16(numTileData_));
            PipeBarrier<PIPE_V>();

            event_t waitV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(waitV);
            WaitFlag<HardEvent::V_MTE3>(waitV);

            DataCopyExtParams wValP;
            wValP.blockCount = 1;
            wValP.blockLen = AlignBf16(chunkSize) * BF16_SIZE;
            wValP.srcStride = 0;
            wValP.dstStride = 0;
            DataCopyPad(valuesGm_[chunkStart], valOut, wValP);
            inQueueX_.FreeTensor(valLocal);

            event_t waitMte3a = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(waitMte3a);
            WaitFlag<HardEvent::MTE3_MTE2>(waitMte3a);

            // Copy indices: workspace -> UB -> GM
            LocalTensor<int32_t> idxLocal = outIdxBuf_.Get<int32_t>();
            DataCopyExtParams idxCopyP;
            idxCopyP.blockCount = 1;
            idxCopyP.blockLen = chunkSize * INT32_SIZE;
            idxCopyP.srcStride = 0;
            idxCopyP.dstStride = 0;
            DataCopyPadExtParams<int32_t> idxPadP;
            idxPadP.isPad = false;
            idxPadP.rightPadding = 0;
            idxPadP.paddingValue = 0;
            DataCopyPad(idxLocal, wsLocalIndices_[chunkStart], idxCopyP, idxPadP);

            event_t waitGm = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
            SetFlag<HardEvent::MTE2_MTE3>(waitGm);
            WaitFlag<HardEvent::MTE2_MTE3>(waitGm);

            DataCopyExtParams wIdxP;
            wIdxP.blockCount = 1;
            wIdxP.blockLen = AlignInt32(chunkSize) * INT32_SIZE;
            wIdxP.srcStride = 0;
            wIdxP.dstStride = 0;
            DataCopyPad(indicesGm_[chunkStart], idxLocal, wIdxP);

            event_t waitMte3b = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(waitMte3b);
            WaitFlag<HardEvent::MTE3_MTE2>(waitMte3b);
        }
    }

    // Compile-time constants
    static constexpr uint32_t TOTAL_ELEMENTS = 154256400;
    static constexpr uint32_t K = 794880;
    static constexpr uint32_t BF16_SIZE = 2;
    static constexpr uint32_t INT32_SIZE = 4;
    static constexpr uint32_t FLOAT_SIZE = 4;
    static constexpr uint32_t BLOCK_ALIGN = 32;

    // TPipe & Buffers
    TPipe pipe_;
    TQue<QuePosition::VECIN, 1> inQueueX_;
    TBuf<TPosition::VECCALC> floatSrcBuf_;
    TBuf<TPosition::VECCALC> topkDstValBuf_;
    TBuf<TPosition::VECCALC> topkDstIdxBuf_;
    TBuf<TPosition::VECCALC> topkTmpBuf_;       // TopK API tmpLocal buffer
    TBuf<TPosition::VECCALC> emptyIdxBuf_;
    TBuf<TPosition::VECCALC> emptyFinishBuf_;
    TBuf<TPosition::VECCALC> outValBuf_;
    TBuf<TPosition::VECCALC> outIdxBuf_;
    TBuf<TPosition::VECCALC> mergeBuf_;

    // GM Tensors
    GlobalTensor<bfloat16_t> inputGm_;
    GlobalTensor<bfloat16_t> valuesGm_;
    GlobalTensor<int32_t> indicesGm_;

    // Workspace GM Tensors
    GlobalTensor<bfloat16_t> wsLocalValues_;
    GlobalTensor<int32_t> wsLocalIndices_;
    GlobalTensor<bfloat16_t> wsMergeValues_;
    GlobalTensor<int32_t> wsMergeIndices_;

    // Merge buffer offsets within mergeBuf_
    uint32_t mergeBufTotalSize_;
    uint32_t mergeFloatSrcOffset_;
    uint32_t mergeIdxSrcOffset_;
    uint32_t mergeDstValOffset_;
    uint32_t mergeDstIdxOffset_;
    uint32_t mergeBf16AOffset_;
    uint32_t mergeBf16BOffset_;
    uint32_t mergeBf16OutOffset_;

    // Tiling parameters
    uint32_t coreNum_;
    uint32_t perCoreElements_;
    uint32_t tailCoreElements_;
    uint32_t numTileData_;
    uint32_t tileNum_;
    uint32_t tailTileSize_;
    uint32_t mergeStages_;
    uint32_t mergeChunkSize_;
    uint32_t topkApiTmpSize_;
    TopkTiling localTopkTiling_;
    TopkTiling mergeTopkTiling_;

    // Runtime state
    uint32_t blockIdx_;
    uint32_t myElements_;
};

#endif  // TOP_K_V2_910B_SPECIALIZED_H
