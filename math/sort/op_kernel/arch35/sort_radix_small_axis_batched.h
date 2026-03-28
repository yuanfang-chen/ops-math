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
#include "sort_tiling_data.h"

namespace Sort {
using namespace AscendC;

// ---------------------------------------------------------------------------
// SIMT thread count for small-axis helpers.
// Keep this small: InitIndices and CompareExchange work on at most
// segmentsPerBatch (<=256 for typical tiling) items per launch.
// ---------------------------------------------------------------------------
constexpr uint32_t SMALL_AXIS_SIMT_THREADS = 256;

// ---------------------------------------------------------------------------
// SimtInitIndices
//   Each thread initialises one (seg, elem) slot: indices[seg * idxRowElems + elem] = elem.
//   totalWork = validSegs * segmentLen
//   Template parameter Dummy is unused but required to avoid duplicate-symbol
//   errors when this header is included in multiple translation units.
// ---------------------------------------------------------------------------
template <int Dummy = 0>
__simt_vf__ LAUNCH_BOUND(SMALL_AXIS_SIMT_THREADS) __aicore__
void SimtInitIndices(uint32_t validSegs, uint32_t segmentLen, uint32_t idxRowElems,
    __ubuf__ uint16_t *idxBase)
{
    uint32_t totalWork = validSegs * segmentLen;
    for (int32_t tid = Simt::GetThreadIdx(); tid < static_cast<int32_t>(totalWork); tid += SMALL_AXIS_SIMT_THREADS) {
        uint32_t seg  = static_cast<uint32_t>(tid) / segmentLen;
        uint32_t elem = static_cast<uint32_t>(tid) % segmentLen;
        idxBase[seg * idxRowElems + elem] = static_cast<uint16_t>(elem);
    }
}

// ---------------------------------------------------------------------------
// SimtCompareExchangeAscend / SimtCompareExchangeDescend
//   For one fixed pairOffset, each thread handles one segment:
//     load left/right, conditionally swap value and index in-place.
//   Ascending:  swap iff left > right
//   Descending: swap iff left < right
//   Equal values are never swapped (stable).
// ---------------------------------------------------------------------------
template <typename T>
__simt_vf__ LAUNCH_BOUND(SMALL_AXIS_SIMT_THREADS) __aicore__
void SimtCompareExchangeAscend(uint32_t validSegs, uint32_t pairOffset,
    uint32_t valueRowElems, uint32_t idxRowElems,
    __ubuf__ T       *valueBase,
    __ubuf__ uint16_t *idxBase)
{
    for (int32_t tid = Simt::GetThreadIdx(); tid < static_cast<int32_t>(validSegs); tid += SMALL_AXIS_SIMT_THREADS) {
        uint32_t vOff = static_cast<uint32_t>(tid) * valueRowElems + pairOffset;
        uint32_t iOff = static_cast<uint32_t>(tid) * idxRowElems  + pairOffset;
        T left  = valueBase[vOff];
        T right = valueBase[vOff + 1];
        if (left > right) {
            valueBase[vOff]     = right;
            valueBase[vOff + 1] = left;
            uint16_t tmp   = idxBase[iOff];
            idxBase[iOff]     = idxBase[iOff + 1];
            idxBase[iOff + 1] = tmp;
        }
    }
}

template <typename T>
__simt_vf__ LAUNCH_BOUND(SMALL_AXIS_SIMT_THREADS) __aicore__
void SimtCompareExchangeDescend(uint32_t validSegs, uint32_t pairOffset,
    uint32_t valueRowElems, uint32_t idxRowElems,
    __ubuf__ T       *valueBase,
    __ubuf__ uint16_t *idxBase)
{
    for (int32_t tid = Simt::GetThreadIdx(); tid < static_cast<int32_t>(validSegs); tid += SMALL_AXIS_SIMT_THREADS) {
        uint32_t vOff = static_cast<uint32_t>(tid) * valueRowElems + pairOffset;
        uint32_t iOff = static_cast<uint32_t>(tid) * idxRowElems  + pairOffset;
        T left  = valueBase[vOff];
        T right = valueBase[vOff + 1];
        if (left < right) {
            valueBase[vOff]     = right;
            valueBase[vOff + 1] = left;
            uint16_t tmp   = idxBase[iOff];
            idxBase[iOff]     = idxBase[iOff + 1];
            idxBase[iOff + 1] = tmp;
        }
    }
}

// ---------------------------------------------------------------------------
// Main class
// ---------------------------------------------------------------------------
template <typename T, typename OUT_IDX_T, bool IsDescend>
class SortStableSmallAxisBatched {
public:
    __aicore__ inline SortStableSmallAxisBatched() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx, GM_ADDR workspace,
        const SortRegBaseTilingData *tilingData, TPipe *pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint32_t AlignUpBytes(uint32_t bytes) const;
    __aicore__ inline uint32_t GetRowElems(uint32_t elemCount, uint32_t elemBytes) const;
    __aicore__ inline uint32_t ComputeValidSegs(uint32_t batchId) const;
    __aicore__ inline void LoadBatch(int64_t segStart, uint32_t validSegs);
    __aicore__ inline void InitIndices(uint32_t validSegs);
    __aicore__ inline bool NeedSwap(T left, T right) const;
    __aicore__ inline void CompareExchangePair(__ubuf__ T *valueBase, __ubuf__ uint16_t *idxBase) const;
    __aicore__ inline void CompareExchangePairAcrossSegs(uint32_t validSegs, uint32_t pairOffset);
    __aicore__ inline void OddEvenPassByPair(uint32_t validSegs, uint32_t startOffset);
    __aicore__ inline void ProcessGeneralOddEven(uint32_t validSegs);
    __aicore__ inline void StoreBatch(int64_t segStart, uint32_t validSegs);

    // Whether to use SIMT path (only when validSegs is large enough to benefit)
    __aicore__ inline bool UseSimt(uint32_t validSegs) const
    {
        // SIMT launch overhead is only worth it when there are enough segments.
        // Threshold chosen conservatively; can be tuned later.
        return validSegs >= 8;
    }

    TPipe *pipe_ = nullptr;
    const SortRegBaseTilingData *tilingData_ = nullptr;

    GlobalTensor<T> inputXGm_;
    GlobalTensor<T> outValueGm_;
    GlobalTensor<OUT_IDX_T> outIdxGm_;

    TBuf<TPosition::VECCALC> valueBuf_;
    TBuf<TPosition::VECCALC> idxBuf_;
    TBuf<TPosition::VECCALC> idxOutBuf_;

    LocalTensor<T> values_;
    LocalTensor<uint16_t> indices_;
    LocalTensor<OUT_IDX_T> idxOut_;

    uint32_t blockIdx_ = 0;
    uint32_t blockDim_ = 0;
    uint32_t segmentLen_ = 0;
    uint32_t segmentsPerBatch_ = 0;
    uint32_t batchNum_ = 0;
    uint32_t blockUbSize_ = 0;
    int64_t totalSegs_ = 0;
    uint32_t valueRowElems_ = 0;
    uint32_t idxRowElems_ = 0;
    uint32_t idxOutRowElems_ = 0;
};

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::AlignUpBytes(uint32_t bytes) const
{
    if (blockUbSize_ == 0) {
        return bytes;
    }
    return ((bytes + blockUbSize_ - 1U) / blockUbSize_) * blockUbSize_;
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::GetRowElems(
    uint32_t elemCount, uint32_t elemBytes) const
{
    uint32_t rowBytes = AlignUpBytes(elemCount * elemBytes);
    return rowBytes / elemBytes;
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR idx,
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
    blockUbSize_ = Ops::Base::GetUbBlockSize();
    totalSegs_ = tilingData_->unsortedDimNum;
    valueRowElems_ = GetRowElems(segmentLen_, sizeof(T));
    idxRowElems_ = GetRowElems(segmentLen_, sizeof(uint16_t));
    idxOutRowElems_ = GetRowElems(segmentLen_, sizeof(OUT_IDX_T));

    inputXGm_.SetGlobalBuffer((__gm__ T *)x);
    outValueGm_.SetGlobalBuffer((__gm__ T *)y);
    outIdxGm_.SetGlobalBuffer((__gm__ OUT_IDX_T *)idx);

    if (segmentLen_ == 0 || segmentsPerBatch_ == 0) {
        return;
    }

    pipe_->InitBuffer(valueBuf_, segmentsPerBatch_ * valueRowElems_ * sizeof(T));
    pipe_->InitBuffer(idxBuf_, segmentsPerBatch_ * idxRowElems_ * sizeof(uint16_t));
    pipe_->InitBuffer(idxOutBuf_, segmentsPerBatch_ * idxOutRowElems_ * sizeof(OUT_IDX_T));

    values_ = valueBuf_.Get<T>();
    indices_ = idxBuf_.Get<uint16_t>();
    idxOut_ = idxOutBuf_.Get<OUT_IDX_T>();
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline uint32_t SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::ComputeValidSegs(uint32_t batchId) const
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

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::LoadBatch(int64_t segStart,
    uint32_t validSegs)
{
    if (validSegs == 0) {
        return;
    }
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams copyParam{1, static_cast<uint32_t>(segmentLen_ * sizeof(T)), 0, 0, 0};
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        int64_t gmOffset = (segStart + static_cast<int64_t>(seg)) * static_cast<int64_t>(segmentLen_);
        DataCopyPad(values_[seg * valueRowElems_], inputXGm_[gmOffset], copyParam, padParams);
    }
    event_t eventId = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::InitIndices(uint32_t validSegs)
{
    if (UseSimt(validSegs)) {
        // SIMT path: each thread initialises one (seg, elem) slot in parallel.
        Simt::VF_CALL<SimtInitIndices<>>(
            Simt::Dim3(SMALL_AXIS_SIMT_THREADS),
            validSegs, segmentLen_, idxRowElems_,
            (__ubuf__ uint16_t *)indices_.GetPhyAddr());
    } else {
        // Scalar fallback for tiny validSegs counts.
        __ubuf__ uint16_t *idxPtr = (__ubuf__ uint16_t *)indices_.GetPhyAddr();
        for (uint32_t seg = 0; seg < validSegs; ++seg) {
            uint32_t idxBase = seg * idxRowElems_;
            for (uint32_t j = 0; j < segmentLen_; ++j) {
                idxPtr[idxBase + j] = static_cast<uint16_t>(j);
            }
        }
    }
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline bool SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::NeedSwap(T left, T right) const
{
    if constexpr (IsDescend) {
        return left < right;
    }
    return left > right;
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::CompareExchangePair(
    __ubuf__ T *valueBase, __ubuf__ uint16_t *idxBase) const
{
    T leftValue = valueBase[0];
    T rightValue = valueBase[1];
    if (!NeedSwap(leftValue, rightValue)) {
        return;
    }
    valueBase[0] = rightValue;
    valueBase[1] = leftValue;

    uint16_t tmpIdx = idxBase[0];
    idxBase[0] = idxBase[1];
    idxBase[1] = tmpIdx;
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::CompareExchangePairAcrossSegs(
    uint32_t validSegs, uint32_t pairOffset)
{
    if (UseSimt(validSegs)) {
        // SIMT path: each of SMALL_AXIS_SIMT_THREADS threads handles one segment
        // for the fixed pairOffset.  We dispatch two separate templates so that
        // the IsDescend branch is resolved at compile time rather than inside the
        // SIMT kernel (SIMT functions cannot use non-type template parameters that
        // reference outer class template parameters directly).
        if constexpr (IsDescend) {
            Simt::VF_CALL<SimtCompareExchangeDescend<T>>(
                Simt::Dim3(SMALL_AXIS_SIMT_THREADS),
                validSegs, pairOffset,
                valueRowElems_, idxRowElems_,
                (__ubuf__ T *)values_.GetPhyAddr(),
                (__ubuf__ uint16_t *)indices_.GetPhyAddr());
        } else {
            Simt::VF_CALL<SimtCompareExchangeAscend<T>>(
                Simt::Dim3(SMALL_AXIS_SIMT_THREADS),
                validSegs, pairOffset,
                valueRowElems_, idxRowElems_,
                (__ubuf__ T *)values_.GetPhyAddr(),
                (__ubuf__ uint16_t *)indices_.GetPhyAddr());
        }
    } else {
        // Scalar fallback with 4-way unrolling.
        __ubuf__ T *valueSegPtr = ((__ubuf__ T *)values_.GetPhyAddr()) + pairOffset;
        __ubuf__ uint16_t *idxSegPtr = ((__ubuf__ uint16_t *)indices_.GetPhyAddr()) + pairOffset;
        uint32_t seg = 0;
        for (; seg + 3 < validSegs; seg += 4) {
            CompareExchangePair(valueSegPtr, idxSegPtr);
            valueSegPtr += valueRowElems_;
            idxSegPtr += idxRowElems_;

            CompareExchangePair(valueSegPtr, idxSegPtr);
            valueSegPtr += valueRowElems_;
            idxSegPtr += idxRowElems_;

            CompareExchangePair(valueSegPtr, idxSegPtr);
            valueSegPtr += valueRowElems_;
            idxSegPtr += idxRowElems_;

            CompareExchangePair(valueSegPtr, idxSegPtr);
            valueSegPtr += valueRowElems_;
            idxSegPtr += idxRowElems_;
        }
        for (; seg < validSegs; ++seg) {
            CompareExchangePair(valueSegPtr, idxSegPtr);
            valueSegPtr += valueRowElems_;
            idxSegPtr += idxRowElems_;
        }
    }
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::OddEvenPassByPair(
    uint32_t validSegs, uint32_t startOffset)
{
    for (uint32_t j = startOffset; j + 1 < segmentLen_; j += 2) {
        CompareExchangePairAcrossSegs(validSegs, j);
    }
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::ProcessGeneralOddEven(
    uint32_t validSegs)
{
    for (uint32_t round = 0; round < segmentLen_; ++round) {
        OddEvenPassByPair(validSegs, 1);
        OddEvenPassByPair(validSegs, 0);
    }
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::StoreBatch(int64_t segStart,
    uint32_t validSegs)
{
    if (validSegs == 0) {
        return;
    }
    DataCopyExtParams valueCopyParam{1, static_cast<uint32_t>(segmentLen_ * sizeof(T)), 0, 0, 0};
    DataCopyExtParams idxCopyParam{1, static_cast<uint32_t>(segmentLen_ * sizeof(OUT_IDX_T)), 0, 0, 0};
    for (uint32_t seg = 0; seg < validSegs; ++seg) {
        int64_t gmOffset = (segStart + static_cast<int64_t>(seg)) * static_cast<int64_t>(segmentLen_);
        uint32_t valueBase = seg * valueRowElems_;
        uint32_t idxBase = seg * idxRowElems_;
        uint32_t idxOutBase = seg * idxOutRowElems_;
        event_t valueEventId = static_cast<event_t>(pipe_->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(valueEventId);
        WaitFlag<HardEvent::S_MTE3>(valueEventId);
        DataCopyPad(outValueGm_[gmOffset], values_[valueBase], valueCopyParam);
        Cast<OUT_IDX_T, uint16_t>(idxOut_[idxOutBase], indices_[idxBase], RoundMode::CAST_NONE, segmentLen_);
        event_t eventId = static_cast<event_t>(pipe_->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventId);
        WaitFlag<HardEvent::S_MTE3>(eventId);
        DataCopyPad(outIdxGm_[gmOffset], idxOut_[idxOutBase], idxCopyParam);
    }
    event_t eventId = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventId);
    WaitFlag<HardEvent::MTE3_S>(eventId);
}

template <typename T, typename OUT_IDX_T, bool IsDescend>
__aicore__ inline void SortStableSmallAxisBatched<T, OUT_IDX_T, IsDescend>::Process()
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
        InitIndices(validSegs);
        ProcessGeneralOddEven(validSegs);
        StoreBatch(segStart, validSegs);
    }
}

} // namespace Sort

#endif
