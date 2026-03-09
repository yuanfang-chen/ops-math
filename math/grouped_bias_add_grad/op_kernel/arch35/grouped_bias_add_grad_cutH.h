/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_bias_add_grad_cutH.h
 * \brief grouped_bias_add_grad_cutH
 */

#ifndef OPS_MATH_GROUPED_BIAS_ADD_SPLIT_GRAD_H
#define OPS_MATH_GROUPED_BIAS_ADD_SPLIT_GRAD_H

#include "kernel_operator.h"
#include "op_kernel/platform.h"
#include "grouped_bias_add_grad_struct.h"

template <typename T>
__aicore__ inline T CeilAlign(T a, T b)
{
    return (a + b - 1) / b * b;
}

template <typename T>
__aicore__ inline T CeilDiv(T a, T b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

namespace GroupedBiasAddGrad {
using namespace AscendC;

// T: data type, U:index type
template<typename T, typename U>
class GroupedBiasAddGradSplitH 
{
using PromoteDataT = float;
constexpr static int64_t BLOCK_BYTE = 128; // 一块128B
constexpr static int64_t BLOCK_SIZE = BLOCK_BYTE / sizeof(T);
constexpr static uint64_t BLOCK_UB_SIZE = 32 / sizeof(T);
constexpr static int64_t CONST1 = 1;
constexpr static int64_t CONST2 = 2;                                                                                                                  
constexpr static int64_t CONST4 = 4;                                                                                                                  
constexpr static int64_t CONST_SIXTY_THREE = 63;
constexpr static float ZERO_VALUE = 0.0;
constexpr static int32_t ELEMENT_ONE_REPEAT_COMPUTE = platform::GetVRegSize() / sizeof(PromoteDataT);
constexpr static uint64_t CACHE_BUF_SIZE = 16 * 1024;
constexpr static int64_t BUFFER_NUM = 2;

#ifdef __CCE_AICORE__
constexpr static AscendC::MicroAPI::CastTrait castTrait0 = {
        AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
        AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
#endif

public:
    __aicore__ inline GroupedBiasAddGradSplitH(){};
    __aicore__ inline void Init(GM_ADDR grad_y, GM_ADDR group_idx, GM_ADDR grad_bias, 
                                                const GroupedBiasAddGradCutHTilingData* tiling);
    __aicore__ inline void CopyDataIn(int64_t offset, int64_t curDimA, int64_t blkCount);
    __aicore__ inline void CopyInGroup();
    __aicore__ inline void Process();
    __aicore__ inline void CopyDataOut(int64_t outputDataOffset, LocalTensor<PromoteDataT>& ubRes, int64_t dimH);
    __aicore__ inline void BinaryRedeuceSum(int64_t loop, int64_t singleH);
    __aicore__ inline void ProcessZeroG(int64_t outputDataOffset, int64_t dimH);
    __aicore__ inline uint64_t FindNearestPower2(uint64_t value);
    __aicore__ inline uint64_t CalLog2(uint64_t value);
    __aicore__ inline uint64_t GetCacheID(const int64_t idx);
    __aicore__ inline void SetGParam(int64_t singleH);
    __aicore__ inline void FindProcessedHLen(int64_t usedUbSize, int64_t G, int64_t curH, int64_t& hMainLen, int64_t& hTailLen, int64_t& loops);
    __aicore__ inline void UpdateCacheAux(const int64_t cacheID, const int64_t stride, const int64_t count);

private:
    const GroupedBiasAddGradCutHTilingData* tilingData_;
    TPipe pipe_;

    // grad_y：输入，grad_idx：组信息，grad_bias：输出，bias的反向
    GlobalTensor<T> gradYGm_;
    GlobalTensor<U> gradIdxGm_;
    GlobalTensor<T> gradBiasGm_;

    // 基本参数
    int64_t blockIdx_;              // 核id
    int64_t curH_;                  // 当前核处理的H大小
    int64_t groupIdxDim_;           // 组数量
    int64_t inputShape_[2];         // 输入维度
    int64_t hBlockCount_;           // H上有多少个128B
    int64_t hMainFactor_;           // H主块长度
    int64_t hTailFactor_;           // H尾块的长度，不是B
    int64_t usedUbSize_;            // 每次可用UB大小
    int64_t useTempBufSize_;        // tempBuf空间大小
    int64_t curUsedUbSize_;         // 用于存放单次处理
    int64_t groupedIdxSize_;        // 存放groupIndex
    int64_t outputSize_;            // 存放输出的大小，做cast可能会用到
    int64_t srcIndex_;              // CopyIn起始地址
    int64_t startIndex_;            // 核起始地址
    bool  groupIdxType_;
    int64_t cacheStride_ = 0;

    // 切G和H共用的Buf
    TQue<TPosition::VECIN, 1> groupIdxQue_;
    TQue<TPosition::VECIN, 1> xQue_;

    // 切G的参数
    int64_t g_;                     // 当前G的大小
    int64_t gId_;                   // 当前处理到第几组
    int64_t blockGNum_;             // 切当前G切的组数
    int64_t mainG_;                 // 主块G的大小
    int64_t tailG_;                 // 尾块G的大小
    int64_t bisectionPos_;          // 最近的2的幂
    int64_t cacheCount_;            // 层级数，用到的tempBuf_相关
    int64_t bisectionTail_;          // blockGNum_ - bisectionPos_

    TBuf<> computeResBuf_;
    TBuf<> tempResBuf_;
    TBuf<> tempBufBuf_;

    // 切H的参数
    int64_t hMainLen_ = 0;
    int64_t hTailLen_ = 0;
    int64_t loops_ = 0;
    TBuf<> outputBuf_;              // 输出空间
    
    // 切G和H共用
    LocalTensor<U> groupIdx_;
    LocalTensor<PromoteDataT> xTensor_;                // 存放搬入数据

    // BinaryReduceSum空间
    LocalTensor<PromoteDataT> computeRes_;  // reduceSum计算结果
    LocalTensor<PromoteDataT> tempRes_;     // 尾块中间结果
    LocalTensor<PromoteDataT> tempBuf_;     // 层级cache缓存

    // 切H的空间
    LocalTensor<PromoteDataT> outputRes_;   // 保存输出
};

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::Init(GM_ADDR grad_y, GM_ADDR group_idx, GM_ADDR grad_bias, 
                                                const GroupedBiasAddGradCutHTilingData* tiling)
{
    blockIdx_ = GetBlockIdx();
    tilingData_ = tiling;

    // 利用tilingData_初始化变量值
    groupIdxType_ = tilingData_->groupIdxType;
    hMainFactor_ = tilingData_->blockFactor;
    curH_ = hMainFactor_;
    if (blockIdx_ == GetBlockNum() - 1) {
        // 尾核处理的H长度
        curH_ = tilingData_->blockTailFactor;
    }
    groupIdxDim_ = tilingData_->groupIdxDim;
    inputShape_[0] = tilingData_->inputShape[0];
    inputShape_[1] = tilingData_->inputShape[1];

    hBlockCount_ = tilingData_->hFactorCount;
    usedUbSize_ = tilingData_->useUbSize;
    groupedIdxSize_ = tilingData_->groupedIdxSize;
    outputSize_ = tilingData_->outputSize;
    useTempBufSize_ = tilingData_->useTempBuf;

    gradYGm_.SetGlobalBuffer((__gm__ T*)grad_y);
    gradIdxGm_.SetGlobalBuffer((__gm__ U*)group_idx);
    gradBiasGm_.SetGlobalBuffer((__gm__ T*)grad_bias);

    pipe_.InitBuffer(groupIdxQue_, 1, groupedIdxSize_);
    pipe_.InitBuffer(tempResBuf_, BLOCK_BYTE);
    pipe_.InitBuffer(computeResBuf_, BLOCK_BYTE);
    pipe_.InitBuffer(tempBufBuf_, useTempBufSize_);
    pipe_.InitBuffer(xQue_, BUFFER_NUM, usedUbSize_);
    pipe_.InitBuffer(outputBuf_, outputSize_);

    computeRes_ = computeResBuf_.template Get<PromoteDataT>();
    tempBuf_ = tempBufBuf_.template Get<PromoteDataT>();
    outputRes_ = outputBuf_.template Get<PromoteDataT>();
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::CopyInGroup()
{
    // 搬入组参数
    groupIdx_ = groupIdxQue_.AllocTensor<U>();
    DataCopyPadExtParams<int64_t> dataCopyPadParams{false, 0, 0, 0};
    DataCopyExtParams dataCopyInParams{1, static_cast<uint32_t>(groupIdxDim_ * sizeof(U)), 0, 0, 0};
    DataCopyPad(groupIdx_, gradIdxGm_, dataCopyInParams, dataCopyPadParams);
    
    groupIdxQue_.EnQue<U>(groupIdx_);
    groupIdx_ = groupIdxQue_.DeQue<U>();

    // 根据类型计算各组元素,[10, 15, 30, 42] -> [10, 5, 15, 12]
    if (groupIdxType_ == 0) { // 偏移，转为长度
        for (int64_t i = groupedIdxSize_ - 1; i >= 1 ; i--) {
            groupIdx_.SetValue(i, groupIdx_.GetValue(i) - groupIdx_.GetValue(i - 1));
        }
    }
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::CopyDataIn(int64_t offset, int64_t curDimA, int64_t blkCount)
{
    // 如果T是b16，则需要先搬到dataIn的下半段，然后regbase转为b32
    xTensor_ = xQue_.AllocTensor<PromoteDataT>();

    DataCopyPadExtParams<T> copyPadExtParams = {false, 0, 0, 0};
    DataCopyExtParams dataCopyParams{0, 0, 0, 0, 0};
    dataCopyParams.blockCount = blkCount;
    dataCopyParams.blockLen = curDimA * sizeof(T);
    dataCopyParams.srcStride = (inputShape_[1] - curDimA) * sizeof(T);
    dataCopyParams.dstStride = 0;

    if constexpr (IsSameType<PromoteDataT, T>::value) {
        // 同类型，直接搬入
        DataCopyPad(xTensor_, this->gradYGm_[offset], dataCopyParams, copyPadExtParams);
        xQue_.EnQue<T>(xTensor_);
    } else {
        LocalTensor<T> inputLocal = xTensor_.template ReinterpretCast<T>();
        int64_t inputOffset = blkCount * CeilAlign<int64_t>(curDimA, BLOCK_UB_SIZE);
        DataCopyPad(inputLocal[inputOffset], this->gradYGm_[offset], dataCopyParams, copyPadExtParams);

        // MTE2同步：等待数据搬入完成
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventId);
        WaitFlag<HardEvent::MTE2_V>(eventId);

        // VF将T->PromoteDataT
        int64_t count = blkCount * CeilAlign<int64_t>(curDimA, BLOCK_UB_SIZE);
        uint16_t loops = CeilDiv<int64_t>(static_cast<int64_t>(count * sizeof(PromoteDataT)), static_cast<int64_t>(platform::GetVRegSize()));
        uint32_t loopsStride = platform::GetVRegSize() / sizeof(PromoteDataT);
        __VEC_SCOPE__
        {
            uint32_t inputOffsetReg = inputOffset;
            __local_mem__ PromoteDataT* dst = (__local_mem__ PromoteDataT*) xTensor_.GetPhyAddr();
            __local_mem__ T* src = (__local_mem__ T*) inputLocal.GetPhyAddr() + inputOffsetReg;
            uint32_t sreg = static_cast<uint32_t>(count);
            AscendC::MicroAPI::MaskReg mask;
            AscendC::MicroAPI::RegTensor<T> aReg;
            AscendC::MicroAPI::RegTensor<PromoteDataT> bReg;
            for (uint16_t i = 0 ; i < loops; i++) {
                mask = AscendC::MicroAPI::UpdateMask<PromoteDataT>(sreg);
                AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(aReg, (__local_mem__ T*)src + i * loopsStride);
                AscendC::MicroAPI::Cast<PromoteDataT, T, castTrait0>(bReg, aReg, mask);
                AscendC::MicroAPI::DataCopy(dst + i * loopsStride, bReg, mask);
            }
        }
        xQue_.EnQue<PromoteDataT>(xTensor_);
    }
    xTensor_ = xQue_.DeQue<PromoteDataT>();
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::Process()
{
    // 计算初始索引
    srcIndex_ = blockIdx_ * hMainFactor_;        // 搬运起始地址，可能变化
    startIndex_ = srcIndex_;                     // 处理过程一直保持不变

    // 搬入group参数
    CopyInGroup();
    // 开始处理
    for (int64_t i = 0; i < groupIdxDim_; i++) {
        g_ = groupIdx_.GetValue(i);
        gId_ = i;

        // 核切到H，主核curH_一定大于BLOCK_SIZE，而尾核curH_可能小于BLOCK_SIZE
        if (g_ == 0) {
            // 空行
            int64_t outputDataOffset = startIndex_ + gId_ * inputShape_[1];
            ProcessZeroG(outputDataOffset, curH_);
        } else if (g_ * BLOCK_SIZE * sizeof(PromoteDataT) > usedUbSize_) {
            // 处理一个Block块，G不能全载，需要将G切分，然后做二分reduceSum
            // 切G设置对H的循环参数
            int64_t hLoops = CeilDiv<int64_t>(curH_, BLOCK_SIZE);
            int64_t mainH = BLOCK_SIZE;
            int64_t tailH = curH_ - (hLoops - 1) * mainH;
            for (int64_t loop = 0; loop < hLoops; loop++) {
                int64_t singleH = mainH;
                if (loop == hLoops - 1) {
                    singleH = tailH;
                }
                // 计算切G的参数及二分累加参数
                SetGParam(singleH);
                BinaryRedeuceSum(loop, singleH);
            }
        } else {
            // G可以全载，找出一次可以处理多少个H，最大为curH_
            // 向右扩展H，分出一次能够处理的最大块数
            FindProcessedHLen(usedUbSize_, g_, curH_, hMainLen_, hTailLen_, loops_);
            for (int64_t j = 0; j < loops_ - 1; j++) {
                int64_t offset = srcIndex_ + j * hMainLen_;
                CopyDataIn(offset, hMainLen_, g_);
                uint32_t srcShape[2] = {static_cast<uint32_t>(g_), static_cast<uint32_t>(hMainLen_)};
                ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(outputRes_, xTensor_, srcShape, false);
                xQue_.FreeTensor(xTensor_);
                int64_t outputDataOffset = startIndex_ + gId_ * inputShape_[1];
                CopyDataOut(outputDataOffset, outputRes_, hMainLen_);
            }
            if (hTailLen_ > 0) {
                // 处理尾块，如果只有一块，直接当尾块
                int64_t offset = srcIndex_ + (loops_ - 1) * hMainLen_;
                CopyDataIn(offset, hTailLen_, g_);
                uint32_t srcShape[2] = {static_cast<uint32_t>(g_), static_cast<uint32_t>(hTailLen_)};
                ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(outputRes_, xTensor_, srcShape, false);
                xQue_.FreeTensor(xTensor_);
                int64_t outputDataOffset = startIndex_ + gId_ * inputShape_[1];
                CopyDataOut(outputDataOffset, outputRes_, hTailLen_);
            }
        }
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventId);
        WaitFlag<HardEvent::MTE3_V>(eventId);
        srcIndex_ += g_ * inputShape_[1];
    }
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::ProcessZeroG(int64_t outputDataOffset, int64_t dimH)
{
    Duplicate<PromoteDataT>(outputRes_, ZERO_VALUE, dimH);
    CopyDataOut(outputDataOffset, outputRes_, dimH);
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::BinaryRedeuceSum(int64_t loop, int64_t singleH)
{
    int64_t singleHAlign = CeilAlign<int64_t>(singleH, BLOCK_UB_SIZE);  // 32字节对齐
    int64_t i = 0;
    // 1.前bisectionTail_块切分的G相同
    for (; i < bisectionTail_; i++) {
        int64_t offsetLeft = srcIndex_ + (loop * BLOCK_SIZE) + (i + bisectionPos_) * mainG_ * inputShape_[1];
        if (i == bisectionTail_ - 1) {
            CopyDataIn(offsetLeft, singleH, tailG_);
        } else {
            CopyDataIn(offsetLeft, singleH, mainG_);
        }
        uint32_t srcShape[2] = {(i == bisectionTail_ - 1) ? static_cast<uint32_t>(tailG_) : static_cast<uint32_t>(mainG_), static_cast<uint32_t>(singleHAlign)};
        tempRes_ = tempResBuf_.template Get<PromoteDataT>();
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(tempRes_, xTensor_, srcShape, false);

        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);

        xQue_.FreeTensor(xTensor_);

        int64_t offsetRight = srcIndex_ + (loop * BLOCK_SIZE) + i * mainG_ * inputShape_[1];
        CopyDataIn(offsetRight, singleH, mainG_);
        srcShape[0] = static_cast<uint32_t>(mainG_);
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, xTensor_, srcShape, false);

        eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);

        xQue_.FreeTensor(xTensor_);
        Add(computeRes_, computeRes_, tempRes_, 1 * singleH);
        tempResBuf_.FreeTensor(tempRes_);
        int64_t cacheID = GetCacheID(i);
        cacheStride_ = CeilDiv<int64_t>(static_cast<int64_t>(singleH), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, singleH);
    }

    // 2.剩下的块
    for (; i < bisectionPos_; i++) {
        int64_t offset = srcIndex_ + (loop * BLOCK_SIZE) + i * mainG_ * inputShape_[1];
        CopyDataIn(offset, singleH, mainG_);
        uint32_t srcShape[2] = {static_cast<uint32_t>(mainG_), static_cast<uint32_t>(singleHAlign)};
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, xTensor_, srcShape, false);

        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);

        xQue_.FreeTensor(xTensor_);

        int64_t cacheID = GetCacheID(i);
        cacheStride_ = CeilDiv<int64_t>(static_cast<int64_t>(singleH), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, singleH);
    }

    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);

    int64_t tmpBufOffest = (cacheCount_ - 1) * cacheStride_;

    // 搬出 CopyOut内保证了V_MTE2
    LocalTensor<PromoteDataT> ubRes = tempBuf_[tmpBufOffest];
    int64_t outputDataOffset = startIndex_ + (loop * BLOCK_SIZE) + gId_ * inputShape_[1];
    CopyDataOut(outputDataOffset, ubRes, singleH);
    // 等待MTE3搬完
    eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::CopyDataOut(int64_t outputDataOffset, LocalTensor<PromoteDataT>& ubRes, int64_t dimH)
{
    // 如果T是b16，则需要将resTensor从b32原地转为b16搬出
    // copyOutParams
    DataCopyExtParams copyOutParams = {1, 1, 0, 0, 0};
    copyOutParams.blockLen = dimH * sizeof(T);
    // DataCopy
    if constexpr (IsSameType<PromoteDataT, T>::value) {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        DataCopyPad(gradBiasGm_[outputDataOffset], ubRes, copyOutParams);
    } else {
        LocalTensor<T> outputLocal = ubRes.template ReinterpretCast<T>();
        Cast(outputLocal, ubRes, RoundMode::CAST_NONE, dimH);
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        DataCopyPad(gradBiasGm_[outputDataOffset], outputLocal, copyOutParams);
    }
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::SetGParam(int64_t singleH)
{
    int64_t singleG = CeilDiv<int64_t>(usedUbSize_, CeilAlign<int64_t>(static_cast<int64_t>(singleH), static_cast<int64_t>(BLOCK_UB_SIZE)) * sizeof(PromoteDataT));           // 单次处理的最大G
    blockGNum_ = CeilDiv<int64_t>(g_, singleG);
    mainG_ = singleG;
    tailG_ = g_ - (blockGNum_ - 1) * mainG_;

    bisectionPos_ = FindNearestPower2(blockGNum_);
    cacheCount_ = CalLog2(bisectionPos_) + 1;
    bisectionTail_ = blockGNum_ - bisectionPos_;
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::FindProcessedHLen(int64_t usedUbSize, int64_t G, int64_t curH, int64_t& hMainLen, int64_t& hTailLen, int64_t& loops)
{
/*
    思路：由于单个块除了尾块已经等于128B了，因此，为了避免最后一次处理的量较小，选择均分    
*/
    int64_t perMaxH = usedUbSize / sizeof(PromoteDataT) / G;
    loops = CeilDiv<int64_t>(curH, perMaxH); // 循环次数
    hMainLen = perMaxH;
    hTailLen = curH - (loops - 1) * hMainLen;
}

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T, U>::UpdateCacheAux(const int64_t cacheID, const int64_t stride, const int64_t count)
{
    // count A轴的大小 * VL
    uint16_t outerLoopTimes =
        CeilDiv<int64_t>(static_cast<int64_t>(count * sizeof(PromoteDataT)), static_cast<int64_t>(platform::GetVRegSize()));
    uint16_t innerLoopTimes = cacheID;
    uint32_t outerLoopStride = ELEMENT_ONE_REPEAT_COMPUTE;
    uint32_t innerLoopStride = stride; // cacahe的每一个idex的块的大小， A轴的大小
    LocalTensor<PromoteDataT> dstTensor = tempBuf_;
    LocalTensor<PromoteDataT> srcTensor = computeRes_;

    __VEC_SCOPE__
    {
        __local_mem__ PromoteDataT* dst = (__local_mem__ PromoteDataT*)dstTensor.GetPhyAddr();
        __local_mem__ PromoteDataT* cah = (__local_mem__ PromoteDataT*)dstTensor.GetPhyAddr() + cacheID * stride;
        __local_mem__ PromoteDataT* src = (__local_mem__ PromoteDataT*)srcTensor.GetPhyAddr();
        uint32_t sreg = static_cast<uint32_t>(count);
        AscendC::MicroAPI::RegTensor<PromoteDataT> aReg, bReg;
        AscendC::MicroAPI::MaskReg pMask;
        for (uint16_t i = 0; i < outerLoopTimes; ++i) { // outerLoopTimes是dimA的大小
            pMask = AscendC::MicroAPI::UpdateMask<PromoteDataT>(sreg);
            DataCopy(aReg, (__local_mem__ PromoteDataT*)src + i * outerLoopStride);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                DataCopy(bReg, (__local_mem__ PromoteDataT*)dst + i * outerLoopStride + j * innerLoopStride);
                Add<PromoteDataT, AscendC::MicroAPI::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
            }
            DataCopy((__local_mem__ PromoteDataT*)cah + i * outerLoopStride, aReg, pMask);
        }
    }
}

template<typename T, typename U>
__aicore__ inline uint64_t GroupedBiasAddGradSplitH<T, U>::FindNearestPower2(uint64_t value) 
{
    if (value == 0) {
        return 0;
    } else if (value <= CONST2) {
        return CONST1;
    } else if (value <= CONST4) {
        return CONST2;
    } else {
        const uint64_t num = value - CONST1;
        const uint64_t pow = CONST_SIXTY_THREE - ScalarCountLeadingZero(num);
        return (CONST1 << pow);
    }
}

template<typename T, typename U>
__aicore__ inline uint64_t GroupedBiasAddGradSplitH<T, U>::CalLog2(uint64_t value)
{
    uint64_t res = 0;
    while (value > 1) {
        value = value >> 1;
        res++;
    }
    return res;
}

template<typename T, typename U>
__aicore__ inline uint64_t GroupedBiasAddGradSplitH<T, U>::GetCacheID(const int64_t idx)
{
    return ScalarGetCountOfValue<CONST1>(idx ^ (idx + CONST1)) - CONST1;
}

} // end namespace

#endif
