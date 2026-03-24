/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORT_RADIX_SMALL_AXIS_BATCHED_H
#define SORT_RADIX_SMALL_AXIS_BATCHED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "op_kernel/platform_util.h"
#include "sort_radix_sort_more_core.h"
#include "sort_tiling_data.h"

namespace Sort {
using namespace AscendC;

constexpr uint32_t SMALL_AXIS_LOCAL_INDEX_BYTES = sizeof(uint16_t);
constexpr uint32_t SMALL_AXIS_BUCKET_COUNTER_BYTES = sizeof(uint16_t);
template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
class SortRadixSmallAxisBatched {
public:
    __aicore__ inline SortRadixSmallAxisBatched() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR workspace,
        const SortRegBaseTilingData *tilingData, TPipe *pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t AlignUpBytes(uint32_t bytes) const;
    __aicore__ inline uint32_t GetRowElems(uint32_t elemCount, uint32_t elemBytes) const;
    __aicore__ inline uint32_t ComputeValidSegs(uint32_t batchId) const;
    __aicore__ inline void LoadBatch(int64_t segStart, uint32_t validSegs);
    __aicore__ inline void InitLocalIndices(uint32_t validSegs);
    __aicore__ inline void TransformKeys(uint32_t validSegs);
    __aicore__ inline void ClearBucketState(uint32_t validSegs);
    __aicore__ inline void BuildSegmentedHistogram(uint32_t passId, uint32_t validSegs);
    __aicore__ inline void BuildSegmentedPrefix(uint32_t validSegs);
    __aicore__ inline void StableSegmentedScatter(uint32_t passId, uint32_t validSegs);
    __aicore__ inline void SwapPingPong();
    __aicore__ inline void StoreBatch(int64_t segStart, uint32_t validSegs);
    __aicore__ inline uint32_t ExtractDigit(KT key, uint32_t passId) const;

    TPipe *pipe_ = nullptr;
    const SortRegBaseTilingData *tilingData_ = nullptr;

    GlobalTensor<T> inputXGm_;
    GlobalTensor<T> outValueGm_;
    GlobalTensor<OUT_IDX_T> outIdxGm_;

    TBuf<TPosition::VECCALC> valuePingBuf_;
    TBuf<TPosition::VECCALC> valuePongBuf_;
    TBuf<TPosition::VECCALC> keyPingBuf_;
    TBuf<TPosition::VECCALC> keyPongBuf_;
    TBuf<TPosition::VECCALC> idxPingBuf_;
    TBuf<TPosition::VECCALC> idxPongBuf_;
    TBuf<TPosition::VECCALC> idxOutBuf_;
    TBuf<TPosition::VECCALC> bucketBuf_;

    LocalTensor<T> valuePing_;
    LocalTensor<T> valuePong_;
    LocalTensor<KT> keyPing_;
    LocalTensor<KT> keyPong_;
    LocalTensor<uint16_t> idxPing_;
    LocalTensor<uint16_t> idxPong_;
    LocalTensor<OUT_IDX_T> idxOut_;
    LocalTensor<uint16_t> bucketState_;

    uint32_t blockIdx_ = 0;
    uint32_t blockDim_ = 0;
    uint32_t segmentLen_ = 0;
    uint32_t segmentsPerBatch_ = 0;
    uint32_t batchNum_ = 0;
    uint32_t bucketNum_ = 0;
    uint32_t passCount_ = 0;
    uint32_t radixBits_ = 0;
    uint32_t blockUbSize_ = 0;
    int64_t totalSegs_ = 0;
    uint32_t valueRowElems_ = 0;
    uint32_t keyRowElems_ = 0;
    uint32_t idxRowElems_ = 0;
    uint32_t idxOutRowElems_ = 0;
    uint32_t bucketRowElems_ = 0;
};

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::AlignUpBytes(uint32_t bytes) const
{
    if (blockUbSize_ == 0) {
        return bytes;
    }
    return ((bytes + blockUbSize_ - 1U) / blockUbSize_) * blockUbSize_;
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::GetRowElems(
    uint32_t elemCount, uint32_t elemBytes) const
{
    uint32_t rowBytes = AlignUpBytes(elemCount * elemBytes);
    return rowBytes / elemBytes;
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx,
    GM_ADDR workspace, const SortRegBaseTilingData *tilingData, TPipe *pipe)
{
    (void)workspace;
    if (tilingData == nullptr || pipe == nullptr) {
        return;
    }
    pipe_ = pipe;
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    blockDim_ = GetBlockNum();
    segmentLen_ = tilingData_->numTileDataSize;
    segmentsPerBatch_ = tilingData_->keyParams0;
    batchNum_ = tilingData_->keyParams1;
    bucketNum_ = tilingData_->keyParams2;
    passCount_ = tilingData_->keyParams3;
    radixBits_ = tilingData_->keyParams4;
    blockUbSize_ = Ops::Base::GetUbBlockSize();
    totalSegs_ = tilingData_->unsortedDimNum;
    valueRowElems_ = GetRowElems(segmentLen_, sizeof(T));
    keyRowElems_ = GetRowElems(segmentLen_, sizeof(KT));
    idxRowElems_ = GetRowElems(segmentLen_, sizeof(uint16_t));
    idxOutRowElems_ = GetRowElems(segmentLen_, sizeof(OUT_IDX_T));
    bucketRowElems_ = GetRowElems(bucketNum_, sizeof(uint16_t));

    inputXGm_.SetGlobalBuffer((__gm__ T *)x);
    outValueGm_.SetGlobalBuffer((__gm__ T *)y);
    outIdxGm_.SetGlobalBuffer((__gm__ OUT_IDX_T *)idx);

    if (segmentLen_ == 0 || segmentsPerBatch_ == 0 || bucketNum_ == 0 || passCount_ == 0) {
        return;
    }

    pipe_->InitBuffer(valuePingBuf_, segmentsPerBatch_ * valueRowElems_ * sizeof(T));
    pipe_->InitBuffer(valuePongBuf_, segmentsPerBatch_ * valueRowElems_ * sizeof(T));
    pipe_->InitBuffer(keyPingBuf_, segmentsPerBatch_ * keyRowElems_ * sizeof(KT));
    pipe_->InitBuffer(keyPongBuf_, segmentsPerBatch_ * keyRowElems_ * sizeof(KT));
    pipe_->InitBuffer(idxPingBuf_, segmentsPerBatch_ * idxRowElems_ * sizeof(uint16_t));
    pipe_->InitBuffer(idxPongBuf_, segmentsPerBatch_ * idxRowElems_ * sizeof(uint16_t));
    pipe_->InitBuffer(idxOutBuf_, segmentsPerBatch_ * idxOutRowElems_ * sizeof(OUT_IDX_T));
    pipe_->InitBuffer(bucketBuf_, segmentsPerBatch_ * bucketRowElems_ * sizeof(uint16_t));

    valuePing_ = valuePingBuf_.Get<T>();
    valuePong_ = valuePongBuf_.Get<T>();
    keyPing_ = keyPingBuf_.Get<KT>();
    keyPong_ = keyPongBuf_.Get<KT>();
    idxPing_ = idxPingBuf_.Get<uint16_t>();
    idxPong_ = idxPongBuf_.Get<uint16_t>();
    idxOut_ = idxOutBuf_.Get<OUT_IDX_T>();
    bucketState_ = bucketBuf_.Get<uint16_t>();
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::ComputeValidSegs(uint32_t batchId) const
{
    int64_t segStart = static_cast<int64_t>(batchId) * static_cast<int64_t>(segmentsPerBatch_);
    int64_t segRemain = totalSegs_ - segStart;
    if (segRemain <= 0) {
        return 0;
    }
    if (segRemain >= static_cast<int64_t>(segmentsPerBatch_)) {
        return segmentsPerBatch_;
    }
    return static_cast<uint32_t>(segRemain);
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::LoadBatch(int64_t segStart,
    uint32_t validSegs)
{
    uint32_t elemCount = validSegs * segmentLen_;
    if (elemCount == 0 || validSegs == 0) {
        return;
    }
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyParam{1, static_cast<uint32_t>(segmentLen_ * sizeof(T)), 0, 0, 0};
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        int64_t gmOffset = (segStart + static_cast<int64_t>(seg)) * static_cast<int64_t>(segmentLen_);
        DataCopyPad(valuePing_[seg * valueRowElems_], inputXGm_[gmOffset], copyParam, padParams);
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::InitLocalIndices(uint32_t validSegs)
{
    __ubuf__ uint16_t *idxPingPtr = (__ubuf__ uint16_t *)idxPing_.GetPhyAddr();
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        uint32_t base = seg * idxRowElems_;
        for (uint32_t j = 0; j < segmentLen_; ++j) {
            idxPingPtr[base + j] = static_cast<uint16_t>(j);
        }
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::TransformKeys(uint32_t validSegs)
{
    __ubuf__ T *valuePingPtr = (__ubuf__ T *)valuePing_.GetPhyAddr();
    __ubuf__ KT *keyPingPtr = (__ubuf__ KT *)keyPing_.GetPhyAddr();
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        uint32_t valueBase = seg * valueRowElems_;
        uint32_t keyBase = seg * keyRowElems_;
        if constexpr (IsSameType<T, float>::value && IsSameType<KT, uint32_t>::value) {
            __ubuf__ uint32_t *valueBitsPtr = (__ubuf__ uint32_t *)(valuePingPtr + valueBase);
            for (uint32_t j = 0; j < segmentLen_; ++j) {
                uint32_t inputBits = valueBitsPtr[j];
                uint32_t andValue = inputBits & XOR_OP_VALUE;
                uint32_t finalMask = (andValue != ZERO_VALUE_FLAG_B32) ? LOWEST_KEY_VALUE_B32 : XOR_OP_VALUE;
                uint32_t result = inputBits ^ finalMask;
                if (result == TWIDDLED_MINUS_ZERO_BITS_FP32) {
                    result = TWIDDLED_ZERO_BITS_FP32;
                }
                if constexpr (IsDescend) {
                    result = ~result;
                }
                keyPingPtr[keyBase + j] = static_cast<KT>(result);
            }
            continue;
        }
        for (uint32_t j = 0; j < segmentLen_; ++j) {
            KT key = static_cast<KT>(valuePingPtr[valueBase + j]);
            if constexpr (IsDescend) {
                key = ~key;
            }
            keyPingPtr[keyBase + j] = key;
        }
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::ClearBucketState(uint32_t validSegs)
{
    uint32_t bucketCount = validSegs * bucketRowElems_;
    Duplicate(bucketState_, static_cast<uint16_t>(0), bucketCount);
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::ExtractDigit(KT key,
    uint32_t passId) const
{
    uint32_t shift = passId * radixBits_;
    return static_cast<uint32_t>((key >> shift) & static_cast<KT>(bucketNum_ - 1));
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::BuildSegmentedHistogram(
    uint32_t passId, uint32_t validSegs)
{
    __ubuf__ KT *keyPingPtr = (__ubuf__ KT *)keyPing_.GetPhyAddr();
    __ubuf__ uint16_t *bucketPtr = (__ubuf__ uint16_t *)bucketState_.GetPhyAddr();
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        uint32_t keyBase = seg * keyRowElems_;
        uint32_t bucketBase = seg * bucketRowElems_;
        for (uint32_t j = 0; j < segmentLen_; ++j) {
            uint32_t digit = ExtractDigit(keyPingPtr[keyBase + j], passId);
            uint16_t count = bucketPtr[bucketBase + digit];
            bucketPtr[bucketBase + digit] = static_cast<uint16_t>(count + 1);
        }
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::BuildSegmentedPrefix(uint32_t validSegs)
{
    __ubuf__ uint16_t *bucketPtr = (__ubuf__ uint16_t *)bucketState_.GetPhyAddr();
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        uint32_t bucketBase = seg * bucketRowElems_;
        uint16_t running = 0;
        for (uint32_t bucket = 0; bucket < bucketNum_; ++bucket) {
            uint16_t count = bucketPtr[bucketBase + bucket];
            bucketPtr[bucketBase + bucket] = running;
            running = static_cast<uint16_t>(running + count);
        }
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::StableSegmentedScatter(
    uint32_t passId, uint32_t validSegs)
{
    __ubuf__ T *valuePingPtr = (__ubuf__ T *)valuePing_.GetPhyAddr();
    __ubuf__ T *valuePongPtr = (__ubuf__ T *)valuePong_.GetPhyAddr();
    __ubuf__ KT *keyPingPtr = (__ubuf__ KT *)keyPing_.GetPhyAddr();
    __ubuf__ KT *keyPongPtr = (__ubuf__ KT *)keyPong_.GetPhyAddr();
    __ubuf__ uint16_t *idxPingPtr = (__ubuf__ uint16_t *)idxPing_.GetPhyAddr();
    __ubuf__ uint16_t *idxPongPtr = (__ubuf__ uint16_t *)idxPong_.GetPhyAddr();
    __ubuf__ uint16_t *bucketPtr = (__ubuf__ uint16_t *)bucketState_.GetPhyAddr();
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        uint32_t valueBase = seg * valueRowElems_;
        uint32_t keyBase = seg * keyRowElems_;
        uint32_t idxBase = seg * idxRowElems_;
        uint32_t bucketBase = seg * bucketRowElems_;
        for (uint32_t j = 0; j < segmentLen_; ++j) {
            KT key = keyPingPtr[keyBase + j];
            uint32_t digit = ExtractDigit(key, passId);
            uint16_t pos = bucketPtr[bucketBase + digit];
            bucketPtr[bucketBase + digit] = static_cast<uint16_t>(pos + 1);
            valuePongPtr[valueBase + pos] = valuePingPtr[valueBase + j];
            keyPongPtr[keyBase + pos] = key;
            idxPongPtr[idxBase + pos] = idxPingPtr[idxBase + j];
        }
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::SwapPingPong()
{
    LocalTensor<T> valueTmp = valuePing_;
    valuePing_ = valuePong_;
    valuePong_ = valueTmp;

    LocalTensor<KT> keyTmp = keyPing_;
    keyPing_ = keyPong_;
    keyPong_ = keyTmp;

    LocalTensor<uint16_t> idxTmp = idxPing_;
    idxPing_ = idxPong_;
    idxPong_ = idxTmp;
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::StoreBatch(int64_t segStart,
    uint32_t validSegs)
{
    if (validSegs == 0) {
        return;
    }
    DataCopyExtParams valueCopyParam{1, static_cast<uint32_t>(segmentLen_ * sizeof(T)), 0, 0, 0};
    DataCopyExtParams idxCopyParam{1, static_cast<uint32_t>(segmentLen_ * sizeof(OUT_IDX_T)), 0, 0, 0};
    __ubuf__ uint16_t *idxPingPtr = (__ubuf__ uint16_t *)idxPing_.GetPhyAddr();
    __ubuf__ OUT_IDX_T *idxOutPtr = (__ubuf__ OUT_IDX_T *)idxOut_.GetPhyAddr();
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        int64_t gmOffset = (segStart + static_cast<int64_t>(seg)) * static_cast<int64_t>(segmentLen_);
        uint32_t valueBase = seg * valueRowElems_;
        uint32_t idxBase = seg * idxRowElems_;
        uint32_t idxOutBase = seg * idxOutRowElems_;
        DataCopyPad(outValueGm_[gmOffset], valuePing_[valueBase], valueCopyParam);
        for (uint32_t j = 0; j < segmentLen_; ++j) {
            idxOutPtr[idxOutBase + j] = static_cast<OUT_IDX_T>(idxPingPtr[idxBase + j]);
        }
        DataCopyPad(outIdxGm_[gmOffset], idxOut_[idxOutBase], idxCopyParam);
    }
}

template <typename T, typename KT, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortRadixSmallAxisBatched<T, KT, OUT_IDX_T, IsDescend>::Process()
{
    if (blockIdx_ >= blockDim_ || segmentLen_ == 0 || segmentsPerBatch_ == 0) {
        return;
    }
    for (uint32_t batchId = blockIdx_; batchId < batchNum_; batchId += blockDim_) {
        uint32_t validSegs = ComputeValidSegs(batchId);
        if (validSegs == 0) {
            continue;
        }
        int64_t segStart = static_cast<int64_t>(batchId) * static_cast<int64_t>(segmentsPerBatch_);
        LoadBatch(segStart, validSegs);
        InitLocalIndices(validSegs);
        TransformKeys(validSegs);
        if (blockIdx_ == 0 && batchId == 0) {
            printf("[small-axis] after_transform pass=0 segLen=%u validSegs=%u\n", segmentLen_, validSegs);
            for (uint32_t j = 0; j < segmentLen_ && j < 16; ++j) {
                printf("[small-axis] transform j=%u value=%f key=0x%x idx=%u\n", j,
                    static_cast<float>(valuePing_.GetValue(j)), static_cast<unsigned int>(keyPing_.GetValue(j)),
                    static_cast<unsigned int>(idxPing_.GetValue(j)));
            }
        }
        for (uint32_t passId = 0; passId < passCount_; ++passId) {
            ClearBucketState(validSegs);
            BuildSegmentedHistogram(passId, validSegs);
            if (blockIdx_ == 0 && batchId == 0) {
                printf("[small-axis] after_hist pass=%u\n", passId);
                for (uint32_t bucket = 0; bucket < bucketNum_ && bucket < 16; ++bucket) {
                    printf("[small-axis] hist bucket=%u val=%u\n", bucket,
                        static_cast<unsigned int>(bucketState_.GetValue(bucket)));
                }
            }
            BuildSegmentedPrefix(validSegs);
            if (blockIdx_ == 0 && batchId == 0) {
                printf("[small-axis] after_prefix pass=%u\n", passId);
                for (uint32_t bucket = 0; bucket < bucketNum_ && bucket < 16; ++bucket) {
                    printf("[small-axis] prefix bucket=%u val=%u\n", bucket,
                        static_cast<unsigned int>(bucketState_.GetValue(bucket)));
                }
            }
            StableSegmentedScatter(passId, validSegs);
            SwapPingPong();
            if (blockIdx_ == 0 && batchId == 0) {
                printf("[small-axis] after_swap pass=%u\n", passId);
                for (uint32_t j = 0; j < segmentLen_ && j < 16; ++j) {
                    printf("[small-axis] swap j=%u value=%f key=0x%x idx=%u\n", j,
                        static_cast<float>(valuePing_.GetValue(j)), static_cast<unsigned int>(keyPing_.GetValue(j)),
                        static_cast<unsigned int>(idxPing_.GetValue(j)));
                }
            }
        }
        if (blockIdx_ == 0 && batchId == 0) {
            printf("[small-axis] before_store pass=%u\n", passCount_);
            for (uint32_t j = 0; j < segmentLen_ && j < 16; ++j) {
                printf("[small-axis] store j=%u value=%f key=0x%x idx=%u\n", j,
                    static_cast<float>(valuePing_.GetValue(j)), static_cast<unsigned int>(keyPing_.GetValue(j)),
                    static_cast<unsigned int>(idxPing_.GetValue(j)));
            }
        }
        StoreBatch(segStart, validSegs);
    }
}

} // namespace Sort

#endif
