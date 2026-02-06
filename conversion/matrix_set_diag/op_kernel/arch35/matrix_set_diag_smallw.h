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
 * \file pad_circular_gather.h
 * \brief pad circular kernel
 */

#ifndef ASCENDC_PAD_CIRCULAR_GATHER_H_
#define ASCENDC_PAD_CIRCULAR_GATHER_H_

#include "kernel_operator.h"
#include "matrix_set_diag_struct.h"
#include "op_kernel/platform_util.h"

namespace MSD {
using namespace AscendC;

template <typename T, int32_t KEY>
class MatrixSetDiagSmallWScatter {
private:
    using RangeType = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    using IdxType = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    using CastType =
        std::conditional_t<sizeof(T) == 1, std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t, int16_t>, T>;
    using OutType = std::conditional_t<sizeof(T) != sizeof(uint64_t), T, uint32_t>;

    constexpr static uint32_t VL_CNT = Ops::Base::GetVRegSize() / sizeof(T);
    constexpr static uint32_t VL_RANGE_CNT = Ops::Base::GetVRegSize() / sizeof(RangeType);

private:
    TPipe* pipe_ = nullptr;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> diagonalGm_;
    GlobalTensor<T> outputGm_;

    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECIN, 1> diagQue_;
    TQue<QuePosition::VECOUT, 1> outQue_; // ub切分轴对应的原始输出
    TBuf<QuePosition::VECCALC> idxBuf_;   // 可能要临时计算，不能类级的

    const MatrixSetDiagTilingData* tdPtr_ = nullptr;
    uint64_t mLastDimsSize_;
    uint64_t mWidth_;
    uint64_t mHeight_;
    uint64_t mDiagLen_;

    uint16_t vlSplitDiag_;

public:
    __aicore__ inline MatrixSetDiagSmallWScatter(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR diagonal, GM_ADDR y, const MatrixSetDiagTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();

        inputGm_.SetGlobalBuffer((__gm__ T*)x);
        diagonalGm_.SetGlobalBuffer((__gm__ T*)diagonal);
        outputGm_.SetGlobalBuffer((__gm__ T*)y);

        pipe_->InitBuffer(inQue_, BUF_NUM, tdPtr_->outTileSize);
        pipe_->InitBuffer(diagQue_, BUF_NUM, tdPtr_->outTileSize);
        // pipe_->InitBuffer(outQue_, BUF_NUM, tdPtr_->outTileSize);
        pipe_->InitBuffer(idxBuf_, VL_SIZE);

        mTD_ = tilingData;
        lastDimsSize_ = mTD_->xRowNum * mTD_->xColNum;
        mWidth_ = mTD_->xColNum;
        mHeight_ = mTD_->xRowNum;
        mDiagLen_ = mTD_->diagLen;

        vlSplitDiag_ = VL_CNT / (mDiagLen_ * mDiagLen_);
        if constexpr (sizeof(T) == 1) {
            vlSplitDiag_ /= sizeof(int16_t);
            if (vlSplitDiag_ == 0) {
                vlSplitDiag_ = 1;
            }
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t startIdx = blockIdx_ * tdPtr_->ubPerCount;
        if (startIdx >= tdPtr_->ubTotalCount) {
            return;
        }

        uint32_t endIdx = (blockIdx_ + 1L) * tdPtr_->ubPerCount;
        endIdx = endIdx < tdPtr_->ubTotalCount ? endIdx : tdPtr_->ubTotalCount;

        LocalTensor<RangeType> idxTensor = idxBuf_.Get<RangeType>();
        GenScatterIndex(idxTensor);

        for (uint32_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t xGMOffset = 0; // TODO 换算
            CopyIn(xGMOffset);
            ScatterDiagonal();
            CopyOut(xGMOffset);
        }
    }

private:
    __aicore__ inline void CopyIn(uint64_t xGMOffset)
    {
        LocalTensor<T> inLocal = inQue_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams = {1u, static_cast<uint32_t>(copyInNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(inLocal, inputGm_[xGMOffset], copyInParams, padParams);
        inQue_.EnQue(inLocal);

        // TODO 换算一下diag里的偏移和数量
        LocalTensor<T> diagLocal = diagQue_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams = {1u, static_cast<uint32_t>(copyInNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(diagLocal, inputGm_[xGMOffset], copyInParams, padParams);
        diagQue_.EnQue(diagLocal);
    }

    __aicore__ inline void ScatterDiagonal(LocalTensor<RangeType>& idxTensor)
    {
        LocalTensor<T> inLocal = inQue_.DeQue<T>();
        LocalTensor<T> diagLocal = diagQue_.DeQue<T>();
        // LocalTensor<T> outLocal = outQue_.AllocTensor<T>();
        // GatherProcessUb2DFw(idxTensor, inLocal, outLocal, ubAxisInCopyNum);
        // outQue_.EnQue(outLocal);
        GatherProcessUb2DFw(idxTensor, inLocal, diagLocal, outLocal, ubAxisInCopyNum);
        // inQue_.FreeTensor(inLocal);
    }

    __aicore__ inline void CopyOut(uint64_t xGMOffset)
    {
        // LocalTensor<T> outLocal = outQue_.DeQue<T>();
        LocalTensor<T> inLocal = inQue_.DeQue<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams = {1u, static_cast<uint32_t>(copyInNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm_[xGMOffset], inLocal, copyInParams, padParams);
        inQue_.FreeTensor(inLocal);
        // outQue_.FreeTensor(outLocal);
    }

    __aicore__ inline void GenScatterIndex(LocalTensor<RangeType>& idxTensor)
    {
        // uint16_t w = mWidth_;
        // uint16_t h = mHeight_;
        uint16_t diagLen = mDiagLen_;

        __local_mem__ RangeType* idxAddr = (__local_mem__ RangeType*)idxTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg maskIdx = MicroAPI::CreateMask<RangeType, MicroAPI::MaskPattern::ALL>();
            MicroAPI::RegTensor<RangeType> lineRange, mergeRange;
            MicroAPI::MaskReg mergeMask;
            MicroAPI::UnalignReg uRegIn;

            MicroAPI::Duplicate(lineRange, -1);
            // 先拷出去，防止索引尾部脏数据
            MicroAPI::DataCopy(idxAddr, lineRange, maskIdx);
            MicroAPI::Arange(mergeRange, 0);

            for (uint16_t i = 0; i < diagLen; i++) {
                MicroAPI::CompareScalar<RangeType, CMPMODE::EQ>(mergeMask, mergeRange, i, maskIdx);
                MicroAPI::Copy<RangeType, MicroAPI::MaskMergeMode::MERGING>(lineRange, mergeRange, mergeMask);
                MicroAPI::Adds(lineRange, lineRange, i * diagLen, mergeMask);
                MicroAPI::DataCopyUnAlign(idxAddr, lineRange, uRegIn, diagLen);
            }
            MicroAPI::DataCopyUnAlignPost(idxAddr, uRegIn, 0);
        }

        if (blockIdx_ == 0) {
            PipeBarrier<PIPE_ALL>();
            for (uint16_t i = 0; i < VL_RANGE_CNT; i++) {
                printf("vvvvv i:%d %d", i, idxTensor.GetValue(i));
            }
        }
    }

    __aicore__ inline void GenScatterIndex2(LocalTensor<RangeType>& idxTensor)
    {
        // 2*VL长度的索引，纯PAD索引占前VL，正常值索引占后VL
        uint32_t lastInDimSize = tdPtr_->inShape[dimNum_ - 1];
        int32_t lastLeftPadNum = tdPtr_->leftPad[dimNum_ - 1];
        uint32_t lastOutDimSize = tdPtr_->outShape[dimNum_ - 1];
        uint16_t lastDimsLeft = vlSplitIn_;
        __local_mem__ RangeType* idxAddr = (__local_mem__ RangeType*)idxTensor.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::MaskReg maskIdx = MicroAPI::CreateMask<RangeType, MicroAPI::MaskPattern::ALL>();
            MicroAPI::RegTensor<RangeType> lineRange, lineRangeNew;
            MicroAPI::MaskReg leftMask, rightMask;
            MicroAPI::RegTensor<RangeType> leftPadIdxReg, rightPadIdxReg;
            MicroAPI::UnalignReg uRegIn;

            // 先拼好-1轴的索引
            MicroAPI::Arange(lineRange, 0);
            // 先拷出去，防止索引尾部脏数据
            MicroAPI::DataCopy(idxAddr, lineRange, maskIdx);

            MicroAPI::Adds(lineRange, lineRange, ((RangeType)-1) * lastLeftPadNum, maskIdx);
            MicroAPI::CompareScalar<RangeType, CMPMODE::LT>(leftMask, lineRange, 0, maskIdx);
            MicroAPI::Arange(leftPadIdxReg, lastInDimSize - lastLeftPadNum);
            MicroAPI::Copy<RangeType, MicroAPI::MaskMergeMode::MERGING>(lineRange, leftPadIdxReg, leftMask);

            MicroAPI::Arange(rightPadIdxReg, ((RangeType)-1) * (lastLeftPadNum + lastInDimSize));
            MicroAPI::CompareScalar<RangeType, CMPMODE::GE>(rightMask, rightPadIdxReg, 0, maskIdx);
            MicroAPI::Copy<RangeType, MicroAPI::MaskMergeMode::MERGING>(lineRange, rightPadIdxReg, rightMask);

            // -2轴有效输入的索引
            __local_mem__ RangeType* idxAddrTmp2 = idxAddr;
            for (uint16_t i = 0; i < lastDimsLeft; i++) {
                RangeType loopStride = (RangeType)lastInDimSize * i;
                MicroAPI::Adds(lineRangeNew, lineRange, loopStride, maskIdx);
                MicroAPI::DataCopyUnAlign(idxAddrTmp2, lineRangeNew, uRegIn, lastOutDimSize);
            }
            MicroAPI::DataCopyUnAlignPost(idxAddrTmp2, uRegIn, 0);
        }
    }

    __aicore__ inline void VlInCopyProc(
        uint16_t inLoops, uint16_t lastInLoops, RangeType idxOffset, uint32_t maskValue, uint32_t lastInMaskValue,
        __local_mem__ T* curInAddr, __local_mem__ T* curOutAddr, MicroAPI::RegTensor<RangeType>& regIdx,
        uint32_t idxPadOffset)
    {
        MicroAPI::RegTensor<T> regData;
        MicroAPI::RegTensor<T> regDataT;
        MicroAPI::RegTensor<RangeType> regIdxBk;
        MicroAPI::RegTensor<RangeType> regNewIdx;
        MicroAPI::UnalignReg uReg;
        uint32_t validMask = maskValue;
        if constexpr (sizeof(T) == 8) {
            validMask = maskValue * 2;
        }
        MicroAPI::MaskReg maskIdx = MicroAPI::UpdateMask<RangeType>(validMask);

        __local_mem__ T* outAddrTmp = curOutAddr;
        MicroAPI::Adds(regIdxBk, regIdx, idxPadOffset, maskIdx);
        for (uint16_t cpIdx = 0; cpIdx < inLoops; cpIdx++) {
            MicroAPI::Adds(regNewIdx, regIdxBk, cpIdx * idxOffset, maskIdx);
            MicroAPI::DataCopyGather(
                (MicroAPI::RegTensor<CastType>&)regData, curInAddr, (MicroAPI::RegTensor<IdxType>&)regNewIdx, maskIdx);
            if constexpr (sizeof(T) != 1) {
                MicroAPI::DataCopyUnAlign(outAddrTmp, regData, uReg, maskValue);
            } else {
                MicroAPI::Pack(regDataT, (MicroAPI::RegTensor<CastType>&)regData);
                MicroAPI::DataCopyUnAlign(outAddrTmp, regDataT, uReg, maskValue);
            }
        }
        MicroAPI::DataCopyUnAlignPost(outAddrTmp, uReg, 0);
        for (uint16_t cpTailIdx = 0; cpTailIdx < lastInLoops; cpTailIdx++) {
            outAddrTmp = curOutAddr + inLoops * maskValue;
            MicroAPI::Adds(regNewIdx, regIdxBk, inLoops * idxOffset, maskIdx);
            MicroAPI::DataCopyGather(
                (MicroAPI::RegTensor<CastType>&)regData, curInAddr, (MicroAPI::RegTensor<IdxType>&)regNewIdx, maskIdx);
            if constexpr (sizeof(T) != 1) {
                MicroAPI::DataCopyUnAlign(outAddrTmp, regData, uReg, lastInMaskValue);
            } else {
                MicroAPI::Pack(regDataT, (MicroAPI::RegTensor<CastType>&)regData);
                MicroAPI::DataCopyUnAlign(outAddrTmp, regDataT, uReg, lastInMaskValue);
            }
            MicroAPI::DataCopyUnAlignPost(outAddrTmp, uReg, 0);
        }
    }

    __aicore__ inline void GatherProcessUb2DFw(
        const LocalTensor<RangeType>& idxTensor, LocalTensor<T>& inTensor, LocalTensor<T>& diagTensor,
        LocalTensor<T>& outTensor, uint16_t ubAxisInCopyNum)
    {
        __local_mem__ RangeType* idxAddrFw = (__local_mem__ RangeType*)idxTensor.GetPhyAddr();
        __local_mem__ T* inAddr = (__local_mem__ T*)inTensor.GetPhyAddr();
        __local_mem__ T* outAddr = (__local_mem__ T*)outTensor.GetPhyAddr();

        uint16_t vlSplitLoopIn = vlSplitIn_;
        RangeType idxOffset = tdPtr_->inStride[dimNum_ - CONST2] * vlSplitLoopIn;
        uint32_t maskValue = tdPtr_->outStride[dimNum_ - CONST2] * vlSplitLoopIn;

        uint16_t copyInPadLoops = static_cast<uint16_t>(ubAxisInCopyNum / vlSplitLoopIn);
        uint16_t lastCopyInPadNum = static_cast<uint16_t>(ubAxisInCopyNum - copyInPadLoops * vlSplitLoopIn);
        uint16_t lastCopyInPadLoops = lastCopyInPadNum == 0 ? 0 : 1;
        uint32_t lastCopyInMaskValue = lastCopyInPadNum * tdPtr_->outStride[dimNum_ - CONST2];

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<RangeType> regIdx;
            MicroAPI::DataCopy(regIdx, idxAddrFw);
            VlInCopyProc(
                copyInPadLoops, lastCopyInPadLoops, idxOffset, maskValue, lastCopyInMaskValue, inAddr, outAddr, regIdx,
                0);
        }
    }
};
} // namespace MSD

#endif