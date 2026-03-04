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
 * \file grouped_bias_add_splitH.h
 * \brief grouped_bias_add_splitH
 */

#ifndef OPS_MATH_GROUPED_BIAS_ADD_SPLIT_GRAD_H
#define OPS_MATH_GROUPED_BIAS_ADD_SPLIT_GRAD_H

template <typename T>
__aicore__ inline T CeilDiv(T a, T b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
};

namespace GroupedBiasAddGrad {
using namespace AscendC;

template<typename T, typename U>
class GroupedBiasAddGradSplitH 
{
constexpr int64_t BLOCK_BYTE = 128; // 一块128B
constexpr int64_t BLOCK_SIZE = BLOCK_BYTE / sizeof(T);
constexpr uint64_t BLOCK_UB_SIZE = 32 / sizeof(T);
constexpr int64_t CONST1 = 1;
constexpr static int32_t ELEMENT_ONE_REPEAT_COMPUTE = platform::GetVRegSize() / sizeof(PromoteDataT);

using PromoteDataT = float;
public:
    __aicore__ inline GroupedBiasAddGradSplitH(){};
    __aicore__ inline Init();
    __aicore__ inline void CopyDataIn();
    __aicore__ inline void Process();
    __aicore__ inline void CopyDataOut();
    __aicore__ inline void BinaryRedeuceSum(int64_t singleH);
    __aicore__ inline uint64_t FindNearestPower2(int64_t num);
    __aicore__ inline uint64_t CalLog2(uint64_t value);
    __aicore__ inline uint64_t GetCacheID(const int64_t idx);
    __aicore__ inline void SetGParam(int64_t singleH);
    __aicore__ inline void FindProcessedHLen(int64_t usedUbSize, int64_t G, int64_t curH, int64_t& hMainLen, int64_t& hTailLen, int64_t loops);
    __aicore__ inline void UpdateCacheAux(const int64_t cacheID, const int64_t stride, const int64_t count)

private:
    const GroupedBiasAddGradCutHTilingData* tilingData_;
    TPipe pipe_;

    GlobalTensor<T> gradYGm_;
    GlobalTensor<T> gradIdxGm_;
    GlobalTensor<T> gradBiasGm_;

    TQue<TPosition::VECIN, 1> groupIdxQue_;
    TBuf<> computeResQue_;
    TBuf<> tempResQue_;
    TBuf<> tempBufQue_;
    TBuf<> xQue_;

    // 基本参数
    int64_t blockIdx_;              // 核id
    int64_t curH_;                  // 当前核处理的H大小
    int64_t groupIdxDim_;           // 组数量
    int64_t InputShape_[2];         // 输入维度
    int64_t hBlockCount_;           // H上有多少个128B
    int64_t hMainFactor_;           // H主块长度
    int64_t hTailFactor_;           // H尾块的长度，不是B
    int64_t usedUbSize_;            // 每次可用UB大小
    int64_t curUsedUbSize_;         // 用于存放单次处理
    int64_t groupedIdxSize_;        // 存放groupIndex
    int64_t outputSize_;            // 存放输出的大小，做cast可能会用到
    int64_t srcIndex_;              // CopyIn起始地址
    int64_t startIndex_;
    bool  groupIdxType_;

    // 切G的参数
    int64_t G_;                     // 当前G的大小
    int64_t gId_;                   // 当前处理到第几组
    int64_t blockGNum_;             // 切当前G切的组数
    int64_t mainG_;                 // 主块G的大小
    int64_t tailG_;                 // 尾块G的大小
    int64_t bisectionPos_;          // 最近的2的幂
    int64_t cacheCount_;            // 层级数，用到的tempBuf_相关
    int64_t bisectionTail;          // blockGNum_ - bisectionPos_

    LocalTensor<T> groupIdx_;

    // BinaryReduceSum空间
    LocalTensor<PromoteDataT> computeRes_;  // reduceSum计算结果
    LocalTensor<PromoteDataT> tempRes_;     // 尾块中间结果
    LocalTensor<PromoteDataT> tempBuf_;     // 层级cache缓存
    LocalTensor<T> xTensor_;                // 存放搬入数据
};

template<typename T, typename U>
__aicore__ inline void GroupedBiasAddGradSplitH<T>::Init(GM_ADDR grad_y, GM_ADDR group_idx, GM_ADDR grad_bias, 
                                                const GroupedBiasAddGradCutHTilingData* tiling)
{
    blockIdx_ = GetBlockIdx();
    tilingData_ = tiling;

    // 利用tilingData_初始化变量值
    groupIdxType_ = tilingData_->groupIdxType;
    curH_ = tilingData_->hMainFactor;
    hMainFactor_ = tilingData_->hMainFactor;
    if (blockIdx_ == GetBlockNum() - 1) {
        curH_ = tilingData_->hTailFactor;
    }
    groupIdxDim_ = tilingData_->groupIdxDim;
    InputShape_ = tilingData_->InputShape;
    hBlockCount_ = tilingData_->hFactorCount;
    usedUbSize_ = tilingData_->useUbSize;
    groupedIdxSize_ = tilingData_->groupedIdxSize;
    outputSize_ = tilingData_->outputSize;

    gradIdxGm_.SetGlobalBuffer((__gm__ U*)group_idx);
    gradYGm_.SetGlobalBuffer((__gm__ T*)grad_y);
    gradBiasGm_.SetGlobalBuffer((__gm__ T*)grad_bias);
    pipe_.InitBuffer(groupIdxQue_, 1, groupedIdxSize_ * sizeof(U));
}

template<typename T, typename U>
__aicore__ inline void CopyInGroup()
{
    // 搬运组参数
    groupIdx_ = groupIdxQue_.AllocTensor<U>();
    DataCopyPadExtParams dataCopyPadParams{false, 0, 0, static_cast<T>(0)};
    DataCopyExtParams dataCopyInParams{1, static_cast<uint32_t>(1 * sizeof(int64_t)), 0, 0, 0};
    DataCopyPad(groupIdx_, gradIdxGm_, dataCopyInParams, dataCopyPadParams);
    groupIdxQue_.EnQue<U>(groupIdx_);
    groupIdx_ = groupIdxQue_.DeQue<U>();

    // 根据类型计算各组元素,[10, 15, 30, 42] -> [10, 5, 15, 12]
    if (groupIdxType_ == 0) { // 偏移，转为长度
        for (int64_t i = groupedIdxSize_ - 1; i >= 1 ; i--) {
            groupIdx_[i] = groupIdx_[i] - groupIdx_[i - 1];
        }
    }
}

template<typename T, typename U>
__aicore__ inline void Process()
{
    // 计算初始索引
    srcIndex_ = blockIdx_ * hMainFactor_;
    startIndex_ = srcIndex_;

    // 搬入group参数
    CopyInGroup();
    
    // 开始处理
    for (int64_t i = 0; i < groupIdxDim_; i++) {
        G_ = groupIdx_[i]; // 当前组个数
        gId_ = i;
        // 核切到H，主核curH_一定大于BLOCK_SIZE，而尾核curH_可能小于BLOCK_SIZE
        int64_t singleH = Std::min(curH_, BLOCK_SIZE);
        if (G_ * singleH > usedUbSize) {
            // 处理一个Block块，G不能全载，需要将G切分，然后分别做reduceSum
            BinaryRedeuceSum(singleH);
        } else {
            // G可以全载，找出一次可以处理多少个H，最大为curH_
            // 向右扩展H，分出一次能够处理的最大块数
            int64_t hMainLen = 0, hTailLen = 0, loops = 0;
            FindProcessedHLen(usedUbSize_, G_, curH_, hMainLen, hTailLen, loops);
            for (int64_t j = 0; j < loops - 1; j++) {
                int64_t offset = srcIndex_ + j * hMainLen;
                CopyDataIn(offset, hMainLen, G_);
                ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(tempRes_, xTensor_, srcShape, false);
                CopyOut();
            }
            // 处理尾块，如果只有一块，直接当尾块
            CopyIn();
            ReduceSum();
            CopyOut();
        }
        srcIndex_ += G_ * InputShape_[1];
    }
}

template<typename T, typename U>
__aicore__ inline void CopyDataIn(int64_t offset, int64_t curDimA, int64_t blkCount)
{
    // 如果T是b16，则需要先搬到dataIn的下半段，然后regbase转为b32
    LocalTensor<T> inputLocal = xTensor_.template ReinterpretCast<T>();

    DataCopyPadExtParams<DataT> copyPadExtParams = {false, 0, 0, 0};
    DataCopyExtParams dataCopyParams{0, 0, 0, 0, 0};
    dataCopyParams.blockCount = blkCount;
    dataCopyParams.blockLen = curDimA * sizeof(T);
    dataCopyParams.srcStride = (InputShape_[1] - curDimA) * sizeof(T);
    dataCopyParams.dstStride = 0;

    DataCopyPad(inputLocal[curUsedUbSize_ / sizeof(T) / 2], this->gradYGm_[offset], dataCopyParams, copyPadExtParams);

    int64_t count = mainG_ * curDimA;

    if (constexpr (!IsSameType<PromoteDataT, T>::value)) {
        // VF将T->PromoteDataT
        uint16_t loops = ops::CeilDiv(static_cast<int64_t>(count * sizeof(PromoteDataT)), static_cast<int64_t>(platform::GetVRegSize()));
        uint32_t loopsStride = platform::GetVRegSize() / sizeof(PromoteDataT);

        __VEC_SCOPE__
        {
            __local_mem__ PromoteDataT* dst = (__local_mem__ PromoteDataT*) xTensor_.GetPhyAddr();
            __local_mem__ T* src = (__local_mem__ T*) inputLocal.GetPhyAddr() + curUsedUbSize_ / sizeof(T) / 2;
            uint32_t sreg = static_cast<uint32_t>(count);
            AscendC::MicroAPI::MaskReg mask;
            AscendC::MicroAPI::RegTensor<T> aReg;
            AscendC::MicroAPI::RegTensor<PromoteDataT> bReg;
            for (uint16_t i = 0 ; i < loops; i++) {
                mask = AscendC::MicroAPI::UpdateMask<PromoteDataT>(sreg);
                DataCopy(aReg, (__local__mem__ T*)src + i * loopsStride);
                AscendC::MicroAPI::Cast<PromoteDataT, T>(bReg, aReg, mask);
                DataCopy(dst + i * loopsStride, bReg, mask);
            }
        }
    }
}

template<typename T, typename U>
__aicore__ inline void CopyDataOut(int64_t tmpBufOffest, int64_t singleH)
{
    // 如果T是b16，则需要将resTensor从b32原地转为b16搬出
    // copyOutParams
    DataCopyExtParams copyOutParams = {1, 1, 0, 0, 0};
    copyOutParams.blockLen = singleH * sizeof(T);
    int64_t outputDataOffset = startIndex_ + gId_ * InputShape_[1];
    // DataCopy
    if constexpr (IsSameType<PromoteDataT, T>::value) {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        DataCopyPad(gradBiasGm_[outputDataOffset], tempBuf_[tmpBufOffest], copyOutParams);
    } else {
        LocalTensor<T> outputLocal = tempBuf_.template ReinterpretCast<T>();
        Cast(outputLocal, tempBuf_[tmpBufOffest], RoundMode::CAST_RINT, singleH);
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        DataCopyPad(gradBiasGm_[outputDataOffset], tempBuf_[tmpBufOffest], copyOutParams);
    }
}

template<typename T, typename U>
__aicore__ inline void SetGParam(int64_t singleH)
{
    int64_t singleG = ops::CeilDiv(curUsedUbSize_ , singleH);           // 单次处理的最大G
    blockGNum_ = ops::CeilDiv(G, singleG);
    mainG_ = singleG;
    tailG_ = G - (blockGNum_ - 1) * mainG_;

    bisectionPos_ = FindNearestPower2(blockGNum_);
    cacheCount_ = CalLog2(bisectionPos_) + 1;
    bisectionTail_ = blockGNum_ - bisectionPos_;
}

template<typename T, typename U>
__aicore__ inline void FindProcessedHLen(int64_t usedUbSize, int64_t G, int64_t curH, int64_t& hMainLen, int64_t& hTailLen, int64_t& loops)
{
/*
    思路：由于单个块除了尾块已经等于128B了，因此，为了避免最后一次处理的量较小，选择均分    
*/
    int64_t perMaxH = usedUbSize / G;
    loops = CeilDiv(curH, perMaxH); // 循环次数
    hMainLen = perMaxH;
    hTailLen = curH - (loops - 1) * hMainLen;
}

template<typename T, typename U>
__aicore__ inline void BinaryRedeuceSum(int64_t singleH)
{
    int64_t singleHAlign = ops::CeilAlign(singleH, BLOCK_SIZE);

    pipe_.InitBuffer(computeResQue_, BLOCK_BYTE);
    pipe_.InitBuffer(tempResQue_, BLOCK_SIZE);
    pipe_.InitBuffer(tempBufQue_, cacheCount_ * BLOCK_SIZE);

    curUsedUbSize_ = usedUbSize - (cacheCount_ + 2) * BLOCK_SIZE;
    pipe_.InitBuffer(xQue_, curUsedUbSize_);

    // 计算切G的参数及二分累加参数
    SetGParam(singleH);

    computeRes_ = computeResQue_.template Get<PromoteDataT>();
    tempRes_ = tempResQue_.template Get<PromoteDataT>();
    tempBuf_ = tempBuf_.template Get<PromoteDataT>();
    xTensor_ = xQue_.template Get<PromoteDataT>();

    int64_t i = 0;
    // 1.前bisectionTail_ - 1块切分的G相同
    for (; i < bisectionTail_ - 1; i++) {
        int64_t offset = srcIndex_ + i + bisectionPos_ * mainG_;
        CopyDataIn(offset, singleH, mainG_);
        uint32_t srcShape[2] = {static_cast<uint32_t>(mainG_), static_cast<uint32_t>(singleHAlign)};
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(tempRes_, xTensor_, srcShape, false);

        int64_t offset = srcIndex_ + index * mainG_;
        CopyDataIn(offset, singleH, mainG_);
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, xTensor_, srcShape, false);
        Add(computeRes_, computeRes_, tempRes_, 1 * singleH);
        int64_t cacheID = GetCacheID(i);
        cacheStride_ = ops::CeilDiv(static_cast<int64_t>(singleH), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, singleH);
    }

    // 2.bisectionTail_块
    for (; i < bisectionPos_; i++) {
        int64_t offset = srcIndex_ + i + bisectionPos_ * mainG_;
        CopyDataIn(offset, singleH, tailG_);
        uint32_t srcShape[2] = {static_cast<uint32_t>(mainG_), static_cast<uint32_t>(singleHAlign)};
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(tempRes_, xTensor_, srcShape, false);

        int64_t offset = srcIndex_ + i * mainG_;
        CopyDataIn(offset, singleH, mainG_);
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, xTensor_, srcShape, false);
        Add(computeRes_, computeRes_, tempRes_, 1 * singleH);
        int64_t cacheID = GetCacheID(i);
        cacheStride_ = ops::CeilDiv(static_cast<int64_t>(singleH), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, singleH);
    }

    // 3.剩下的块
    for (; i < bisectionPos_; i++) {
        CopyDataIn(i, singleH, false);
        ReduceSum<PromoteDataT, AscendC::Pattern::Reduce::RA, true>(computeRes_, xTensor_, srcShape, false);
        int64_t cacheID = GetCacheID(i);
        cacheStride_ = ops::CeilDiv(static_cast<int64_t>(singleH), static_cast<int64_t>(ELEMENT_ONE_REPEAT_COMPUTE)) *
                       ELEMENT_ONE_REPEAT_COMPUTE;
        UpdateCacheAux(cacheID, cacheStride_, singleH);
    }

    int64_t tmpBufOffest = (cacheCount_ - 1) * cacheStride_;

    // 搬出 CopyOut内保证了V_MTE2
    CopyDataOut(outputDataOffset, tmpBufOffest, singleH);
    SetFlag<HardEvent::MTE3_V>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    WaitFlag<HardEvent::MTE3_V>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
}

template<typename T, typename U>
__aicore__ inline void UpdateCacheAux(const int64_t cacheID, const int64_t stride, const int64_t count)
{
    // count A轴的大小 * VL
    uint16_t outerLoopTimes =
        ops::CeilDiv(static_cast<int64_t>(count * sizeof(PromoteDataT)), static_cast<int64_t>(platform::GetVRegSize()));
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
__aicore__ inline uint64_t FindNearestPower2(uint64_t value) 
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
__aicore__ inline uint64_t CalLog2(uint64_t value)
{
    uint64_t res = 0;
    while (value > 1) {
        value = value >> 1;
        res++;
    }
    return res;
}

template<typename T, typename U>
__aicore__ inline uint64_t GetCacheID(const int64_t idx)
{
    return ScalarGetCountOfValue<CONST1>(idx ^ (idx + CONST1)) - CONST1;
}

} // end namespace

#endif
