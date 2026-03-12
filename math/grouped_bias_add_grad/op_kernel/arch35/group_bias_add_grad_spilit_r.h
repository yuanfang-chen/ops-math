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
 * \file repeat_interleave_grad_block_split_r.h
 * \brief repeat interleave grad block split R template
 */

#ifndef GROUPED_BIAS_ADD_GRAD_SPLIT_R_H
#define GROUPED_BIAS_ADD_GRAD_SPLIT_R_H

#include "kernel_operator.h"
#include "platform.h"
#include "reduce_buf_pool.h"
#include "repeat_interleave_grad_base.h"
#include "repeat_interleave_grad_david_tiling_data.h"

namespace GroupedBiasAddGrad {
using namespace AscendC;

template <typename DataT, typename PromoteDataT, typename IndexT>
class GroupedBiasAddGradSplitR
{
public:
    constexpr static int32_t DOUBLE_BUFFER = 2;
    constexpr static uint64_t CONST_VALUE_128 = 128; //二分累加临时分配空间
    constexpr static uint64_t CS_BUF_SIZE = 32; //cumSum临时分配空间

    // constexpr static uint64_t BLOCK_SIZE_BYTE = platform::GetUbBlockSize();
    // constexpr static int32_t ELEMENT_ONE_REPEAT_COMPUTE = platform::GetVRegSize() / sizeof(PromoteDataT);

public:
    __aicore__ inline GroupedBiasAddGradSplitR(TPipe& pipe) : pipe_(pipe)
    {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR groupIdx, GM_ADDR y, GM_ADDR workspace,
        const GroupedBiasAddGradDavidTilingData* __restrict tiling);

    __aicore__ inline void Process();

private:

    __aicore__ inline void CalHLen(int64_t& currRowWidth, int64_t& currBlockIdx, 
                                   int64_t& remailBlocks, int64_t& burstlen, int64_t& inUbBlockLen);
    __aicore__ inline void Mte2GradY(int64_t burstLen, int64_t burstNum, int64_t srcStride, 
                                     int64_t srcGmOffset, int64_t dstGmOffset);
    __aicore__ inline void Mte3GradBias(int64_t burstLen, int64_t burstNum, int64_t dstStride, 
                                     int64_t srcGmOffset, int64_t dstGmOffset);
    __aicore__ inline void BinaryRedeuceSum(
        int64_t inputDataOffset, int64_t outputDataOffset, int32_t dim0, int32_t dim1);


private:
    int32_t blockIdx_ = 0;

    GlobalTensor<DataT> xGm_;
    GlobalTensor<DataT> yGm_;
    GlobalTensor<IndexT> groupIdxGm_;

    TQue<QuePosition::VECIN, 1> inQue_;    
    TQue<QuePosition::VECOUT, 1> outQue_;    
    TBuf<QuePosition::VECCALC> groupIdxBuf_;
    TBuf<QuePosition::VECCALC> groupIdxCastBuf_;
    TBuf<QuePosition::VECCALC> tempBuf_;
    TBuf<QuePosition::VECCALC> cumSumBuf_;

    LocalTensor<IndexT> groupIdxLocal_; // 存groupIdx
    LocalTensor<int64_t> groupIdxCastLocal_; // 存groupIdx
    LocalTensor<PromoteDataT> tempLocal_; // 存groupIdx
    LocalTensor<int64_t> cumSumLocal_; // 存groupIdx

    int64_t BlockStartIdx_; // 当前核起始序列号
    int64_t currBlockFactor_;   //当前核分块数
    int64_t groupedIdxSize_;
    int64_t inputCol_;
    int64_t inputRow_;
    int64_t inUbSize_;
    bool groupIdxType_;
    int64_t cutHDim_;
    int64_t cutGDim_;
    int64_t hTailFactor_;
    int64_t hTailFactorAlign32_;

    const GroupedBiasAddGradDavidTilingData* tiling_;
    TPipe& pipe_;

    // event_t eventId_;
};

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::Init(
    GM_ADDR x, GM_ADDR groupIdx, GM_ADDR y, GM_ADDR workspace,
    const GroupedBiasAddGradDavidTilingData* __restrict tiling)
{
    blockIdx_ = GetBlockIdx();

    tiling_ = tiling;
    cutHDim_ = tiling_->cutHDim;
    cutGDim_ = tiling_->cutGDim;
    hTailFactor_ = tiling_->hTailFactor_;
    hTailFactorAlign32_ = (hTailFactor_ + 32 - 1) / 32 * 32;
    groupedIdxSize_ = tiling_->groupedIdxSize;
    inputRow_ = tiling_->inputShape[0];
    inputCol_ = tiling_->inputShape[1];
    // inUbSize_ = tiling_->useUbSize;
    if constexpr (!IsSameType<IndexT, int64_t>::value && groupIdxType_) {
        inUbSize_ = tiling_->useUbSize - CS_BUF_SIZE - groupedIdxSize_;
        pipe_.InitBuffer(groupIdxCastBuf_, 2 * groupedIdxSize_);
        pipe_.InitBuffer(cumSumBuf_, CS_BUF_SIZE);
    } else {
        inUbSize_ = tiling_->useUbSize;
    }
    groupIdxType_ = tiling_->groupIdxType;
    // if (blockIdx_ >= tiling_->realCoreNum) {
    //     return;
    // }
    if (tiling_->groupIdxType) 

    xGm_.SetGlobalBuffer((__gm__ DataT*)x);
    yGm_.SetGlobalBuffer((__gm__ DataT*)y);
    groupIdxGm_.SetGlobalBuffer((__gm__ IndexT*)groupIdx);

    pipe_.InitBuffer(inQue_, DOUBLE_BUFFER, inUbSize_);
    pipe_.InitBuffer(outQue_, 1, tiling_->outPutSize);
    pipe_.InitBuffer(groupIdxBuf_, groupedIdxSize_);
    pipe_.InitBuffer(tempBuf_, CONST_VALUE_128);

    groupIdxLocal_ = groupIdxBuf_.Get<IndexT>();

    if (blockIdx_ >= tiling_->blockTailStartIndex) {
        BlockStartIdx_ = tiling_->blockTailStartIndex * tiling_->blockFactor + 
                        (blockIdx_ - tiling_->blockTailStartIndex) * tiling_->blockTailFactor;
        currBlockFactor_ = tiling_->blockTailFactor;
    }
    BlockStartIdx_ = blockIdx_ * tiling_->blockFactor;
    currBlockFactor_ = tiling_->blockFactor;
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::Process()
{
    Mte2GroupIdx();
    
    int64_t currRowIdx = 0;
    int64_t currRowCumSum = 0;
    int64_t currRowWidth = 0;
    int64_t currBlockSize = 0;
    int64_t remailBlocks = currBlockFactor_;
    int64_t currBlockIdx = BlockStartIdx_;
    int64_t currBlockLenSize = cutHDim_ == 1 ? hTailFactorAlign32_ : CONST_VALUE_128;
    for (int64_t i = 0; i < currBlockFactor_;) {
        currRowIdx = currBlockIdx / cutHDim_;
        if (groupIdxType_) {
            currRowWidth = groupIdxLocal_.GetValue(currRowIdx);
            if (currRowIdx == 0) {
                currRowCumSum = 0;
            } else {
                uint32_t shape[] = { static_cast<uint32_t>(currRowIdx), 1};
                if constexpr (!IsSameType<IndexT, int64_t>::value) {
                    ReduceSum<IndexT, Pattern::Reduce::AR, false>(cumSumLocal_, groupIdxCastBuf_.Get<int64_t>(), shape, false);
                } else {
                    ReduceSum<IndexT, Pattern::Reduce::AR, false>(cumSumLocal_, groupIdxLocal_, shape, false);
                }
                currRowCumSum = cumSumLocal_.GetValue(0);
            }

        } else {
            currRowWidth = (currRowIdx == 0) ? 
                           groupIdxLocal_.GetValue(0) :
                           (groupIdxLocal_.GetValue(currRowIdx) - groupIdxLocal_.GetValue(currRowIdx - 1));
            if (currRowIdx == 0) {
                currRowCumSum = 0;
            } else {
                currRowCumSum = groupIdxLocal_.GetValue(currRowIdx - 1);
            }
            
        }
        currBlockSize = currRowWidth * currBlockLenSize; // 块size

        if (currBlockSize > inUbSize_) { // UB吃不下一块
            // 二分类加


            remailBlocks -= 1;
            currBlockIdx += 1;
            i += 1;
        } else if (cutHDim_ == 1) {  // 只有1列，UB能吃下一块
            // 
            int64_t burstLen = hTailFactor_;
            int64_t burstNum = currRowWidth;
            int64_t srcStride = 0;//尾头间距，单位为B
            // int64_t dstStride = 0;//尾头间距，单位为32B
            
            int64_t srcGmOffset = currRowCumSum * hTailFactor_ / SizeOf(DataT);
            int64_t dstGmOffset = 0;
            if constexpr (!IsSameType<DataT, float>::value) {
                dstGmOffset = currRowWidth * hTailFactorAlign32_ / SizeOf(DataT);
            }
            mte2GradY(burstLen, burstNum, srcStride, srcGmOffset, dstGmOffset);

            compute();

            // srcStride = 0;//尾头间距，单位为32B
            dstStride = 0;//尾头间距，单位为B
            srcGmOffset = 0;
            dstGmOffset = currRowCumSum * hTailFactor_;
            mte3GradBias(burstLen, burstNum, dstStride, srcGmOffset, dstGmOffset);

            remailBlocks -= 1;
            currBlockIdx += 1;
            i += 1;
        } else { // 多列，UB吃多块
            // 扩展累加
            int64_t inUbBlockLen = 0;
            int64_t burstLen = 0;
            CalHLen(currRowWidth, currBlockIdx, remailBlocks, burstLen, inUbBlockLen);
            int64_t burstNum = currRowWidth;
            int64_t srcStride = inputCol_ * SizeOf(DataT) - burstLen; //尾头间距，单位为B
            // int64_t dstStride = 0;//尾头间距，单位为32B
            
            int64_t leftBlocks = currBlockIdx - cutHDim_ * (currBlockIdx / cutHDim_); // mod(currBlockIdx,cutHDim_)
            int64_t srcGmOffset = currRowCumSum * inputCol_ + leftBlocks * CONST_VALUE_128 / SizeOf(DataT);
            int64_t dstGmOffset = 0;
            if constexpr (!IsSameType<DataT, float>::value) {
                dstGmOffset = currRowWidth * burstLen / SizeOf(DataT);
            }
            mte2GradY(burstLen, burstNum, srcStride, srcGmOffset, dstGmOffset);

            compute();

            burstLen = hTailFactor_;
            burstNum = currRowWidth;
            // srcStride = 0;//尾头间距，单位为32B
            dstStride = inputCol_ * SizeOf(DataT) - burstLen;//尾头间距，单位为B
            srcGmOffset = 0;
            dstGmOffset = currRowCumSum * inputCol_ + leftBlocks * CONST_VALUE_128 / SizeOf(DataT);
            mte3GradBias(burstLen, burstNum, dstStride, srcGmOffset, dstGmOffset);

            remailBlocks -= inUbBlockLen;
            currBlockIdx += inUbBlockLen;
            i += inUbBlockLen;
        }

    }
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::CalHLen(int64_t& currRowWidth, 
                                                                                      int64_t& currBlockIdx, 
                                                                                      int64_t& remailBlocks,
                                                                                      int64_t& burstlen,
                                                                                      int64_t& inUbBlockLen);
{
    int64_t leftBlocks = currBlockIdx - cutHDim_ * (currBlockIdx / cutHDim_); // mod(currBlockIdx,cutHDim_)
    int64_t rightBlocks = cutHDim_ - leftBlocks;
    int64_t useBlocks = remailBlocks > rightBlocks ? rightBlocks : remailBlocks; //取min，不跨行
    int64_t maxInUbBlocks = inUbSize_ / (currRowWidth * CONST_VALUE_128);

    inUbBlockLen = maxInUbBlocks > useBlocks ? useBlocks : maxInUbBlocks;

    if (maxInUbBlocks >= useBlocks){
        inUbBlockLen = useBlocks;
        burstlen = (useBlocks - 1) * CONST_VALUE_128 + hTailFactorAlign32_;
    } else {
        if (useBlocks == maxInUbBlocks + 1) {
            int64_t totalSize = currRowWidth * (maxInUbBlocks * CONST_VALUE_128 + hTailFactorAlign32_);
            inUbBlockLen = inUbSize_ >= totalSize ? useBlocks : maxInUbBlocks;
            burstlen = inUbSize_ >= totalSize ? 
                    (maxInUbBlocks * CONST_VALUE_128 + hTailFactorAlign32_) : 
                    maxInUbBlocks * CONST_VALUE_128;
        } else {
            inUbBlockLen = maxInUbBlocks;
            burstlen = maxInUbBlocks * CONST_VALUE_128;
        }
    }
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::Mte2GroupIdx()
{
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = 1;
    copyInParams.blockLen = groupedIdxSize_;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    DataCopyPadExtParams<IndexT> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyPad(groupIdxLocal_, groupIdxGm_, copyInParams, dataCopyPadExtParams);

    if constexpr (!IsSameType<IndexT, int64_t>::value) {
        Cast(groupIdxCastBuf_.Get<int64_t>(), groupIdxLocal_, RoundMode::CAST_NONE, cutGDim_);
    }

    // SetFlag<HardEvent::MTE2_V>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    // WaitFlag<HardEvent::MTE2_V>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::Mte2GradY(int64_t burstLen, 
                                                                                        int64_t burstNum, 
                                                                                        int64_t dstStride, 
                                                                                        int64_t srcGmOffset, 
                                                                                        int64_t dstGmOffset)
{
    LocalTensor<T> inUbLocal = inQue_.AllocTensor<DataT>();
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = burstNum;
    copyInParams.blockLen = burstLen;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = dstStride;
    DataCopyPadExtParams<IndexT> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyPad(inUbLocal[dstGmOffset], xGm_[srcGmOffset], copyInParams, dataCopyPadExtParams);
    inQue_.EnQue<DataT>(inUbLocal);
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::Compute(int64_t burstLen, 
                                                                                        int64_t burstNum, 
                                                                                        int64_t srcStride, 
                                                                                        int64_t srcGmOffset, 
                                                                                        int64_t dstGmOffset)
{
    LocalTensor<DataT> inUbLocal = inQue_.DeQue<DataT>();
    LocalTensor<DataT> outUbLocal = outQue_.AllocTensor<DataT>();

    // cast补充

    // reduceSum补充

    outQue_.EnQue<DataT>(outUbLocal);
    inQue_.FreeTensor(outUbLocal);
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::Mte3GradBias(int64_t burstLen, 
                                                                                        int64_t burstNum, 
                                                                                        int64_t srcStride, 
                                                                                        int64_t srcGmOffset, 
                                                                                        int64_t dstGmOffset)
{
    LocalTensor<T> outUbLocal = outQue_.DeQue<DataT>();
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = burstNum;
    copyInParams.blockLen = burstLen;
    copyInParams.srcStride = srcStride;
    copyInParams.dstStride = 0;
    DataCopyPadExtParams<IndexT> dataCopyPadExtParams = {false, 0, 0, 0};
    DataCopyPad(yGm_[dstGmOffset], outUbLocal[srcGmOffset], copyInParams, dataCopyPadExtParams);
    outQue_.FreeTensor(outUbLocal);
    
}

template <typename DataT, typename PromoteDataT, typename IndexT>
__aicore__ inline void GroupedBiasAddGradSplitR<DataT, PromoteDataT, IndexT>::BinaryRedeuceSum(
    int64_t inputDataOffset, int64_t outputDataOffset, int32_t dim0, int32_t dim1)
{
    int32_t rMainFactor = tiling_->rFactor;
    int32_t rTailFactor = dim0 - rMainFactor * (rCount_ - 1);
    int64_t tailIndex = rCount_ - 1;

    int32_t dimR = rMainFactor;
    int32_t dimA = dim1;
    int32_t dimAAlign = ops::CeilAlign(dimA, static_cast<int32_t>(BLOCK_SIZE_BYTE / sizeof(DataT)));
    for (int64_t i = 0; i < bisectionTail_; i++) {
        LocalTensor<DataT> tensorLeft;
        bufPool_.template AllocTensor<true, DataT>(tensorLeft);
        LocalTensor<PromoteDataT> computeLeft;
        // 从gm搬入ub内的tensor自动补pad到block对齐
        CopyInData<false>(i, tensorLeft, computeLeft, inputDataOffset, dimR, dimA);

        LocalTensor<DataT> tensorRight;
        bufPool_.template AllocTensor<true, DataT>(tensorRight);
        LocalTensor<PromoteDataT> computeRight;
        if (i + bisectionPos_ == tailIndex && rTailFactor < rMainFactor) {
            // CopyInData内已经保证了MTE2_V的同步
            CopyInData<true>(i, tensorRight, computeRight, inputDataOffset, rTailFactor, dimA);
            Duplicate<PromoteDataT>(computeRight[rTailFactor * dimAAlign], 0, (rMainFactor - rTailFactor) * dimAAlign);
        } else {
            CopyInData<true>(i, tensorRight, computeRight, inputDataOffset, dimR, dimA);
        }

        Add(computeLeft, computeLeft, computeRight, dimR * dimAAlign);
        uint32_t srcShape[2] = {static_cast<uint32_t>(dimR), static_cast<uint32_t>(dimAAlign)};
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, computeLeft, srcShape, false);

        // fp32 tensorLeft和computeLeft是同一个tensor，fp16 computeLeft在free时不用index
        bufPool_.FreeTensor(computeLeft);
        bufPool_.FreeTensor(computeRight);
        int64_t cacheID = __RIGUtil::GetCacheID(i);
        cacheStride_ = ops::CeilDiv(static_cast<int64_t>(dimA), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, dimA);
    }

    for (int64_t i = bisectionTail_; i < bisectionPos_; i++) {
        LocalTensor<DataT> tensor;
        bufPool_.template AllocTensor<true, DataT>(tensor);
        LocalTensor<PromoteDataT> computeLeft;

        CopyInData<false>(i, tensor, computeLeft, inputDataOffset, dimR, dimA);
        uint32_t srcShape[2] = {static_cast<uint32_t>(dimR), static_cast<uint32_t>(dimAAlign)};
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, computeLeft, srcShape, false);

        bufPool_.FreeTensor(computeLeft);
        int64_t cacheID = __RIGUtil::GetCacheID(i);
        cacheStride_ = ops::CeilDiv(static_cast<int64_t>(dimA), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, dimA);
    }
    int64_t tmpBufOffest = (cacheCount_ - 1) * cacheStride_;

    // 搬出 CopyOut内保证了V_MTE2
    LocalTensor<PromoteDataT> ubRes = tempBuf_[tmpBufOffest];
    CopyOut(yGm_[outputDataOffset], ubRes, dim1);
    SetFlag<HardEvent::MTE3_V>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    WaitFlag<HardEvent::MTE3_V>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
}
} // namespace RepeatInterleaveGrad

#endif // GROUPED_BIAS_ADD_GRAD_SPLIT_R_H