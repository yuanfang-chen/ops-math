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
    constexpr static uint32_t UB_AXES = (KEY / KEY_BASE) % KEY_BASE; // TilingKey倒数第二维为UB内轴个数
    constexpr static uint32_t VL_CNT = VL_SIZE / sizeof(T);
    constexpr static uint32_t BLOCK_NUM = UB_BLOCK / sizeof(T);
    constexpr static uint32_t MAX_DIM = 8;
    constexpr static int32_t BUF_NUM = 2; // double buffer
    constexpr static int32_t CONST2 = 2;
    constexpr static int32_t CONST3 = 3;
    constexpr static int32_t CONST4 = 4;

private:
    TPipe* pipe_ = nullptr;
    const PadACTilingData* tdPtr_ = nullptr;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> diagonalGm_;
    GlobalTensor<T> outputGm_;

    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECIN, 1> diagQue_;
    TQue<QuePosition::VECOUT, 1> outQueFw_; // ub切分轴对应的原始输出
    TBuf<QuePosition::VECCALC> idxBuf_;

    int32_t blockIdx_{0};
    int32_t dimNum_{0};
    int32_t ubAxis_{0};
    int32_t ubFactor_{0};
    uint16_t vlSplitIn_{0};        // VL切分轴的factor
    bool lastThirdDimInVL_{false}; // 一次VL是否处理后面三根轴

    struct OutIndicesSet {
        uint64_t outIdx[CONST3];
        int32_t count = 0;
    };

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
        pipe_->InitBuffer(outQueFw_, BUF_NUM, tdPtr_->outTileSize);
        pipe_->InitBuffer(idxBuf_, VL_SIZE); // 可能要临时计算，不能类级的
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
        GenGatherIndex(idxTensor);

        uint64_t ubTailFactor = tdPtr_->inShape[ubAxis_] % ubFactor_;
        ubTailFactor = (ubTailFactor == 0) ? ubFactor_ : ubTailFactor;
        for (uint32_t idx = startIdx; idx < endIdx; idx++) {
            uint64_t inIndex[MAX_DIM] = {0, 0, 0, 0, 0, 0, 0, 0};
            uint16_t ubAxisInCopyNum = 0;

            ProcessOneStep(inIndex, ubAxisInCopyNum, idxTensor);
        }
    }

private:
    __aicore__ inline void ProcessOneStep(
        const uint64_t* inIndex, uint16_t ubAxisInCopyNum, LocalTensor<RangeType>& idxTensor)
    {
        CopyIn(inIndex, ubAxisInCopyNum);
        GatherAndCopyOut(ubAxisInCopyNum, inIndex, idxTensor);
    }

    __aicore__ inline void CopyIn(const uint64_t* inIndex, uint16_t ubAxisInCopyNum)
    {
        uint32_t copyInNum = ubAxisInCopyNum * tdPtr_->inStride[ubAxis_];
        uint64_t inAddr = 0;
        for (uint32_t i = 0; i < dimNum_; i++) {
            inAddr += inIndex[i] * tdPtr_->inStride[i];
        }

        LocalTensor<T> inLocal = inQue_.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams = {1u, static_cast<uint32_t>(copyInNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(inLocal, inputGm_[inAddr], copyInParams, padParams);
        inQue_.EnQue(inLocal);
    }

    __aicore__ inline void GatherAndCopyOut(
        uint16_t ubAxisInCopyNum, const uint64_t* inIndex, LocalTensor<RangeType>& idxTensor)
    {
        // 最大支持5维input, ub内至少2根轴，所以最多4根轴
        OutIndicesSet totalOutIdx[CONST4];
        CalOutIndexValue(inIndex, totalOutIdx, CONST4);

        LocalTensor<T> inLocal = inQue_.DeQue<T>();
        LocalTensor<T> outLocalFw = outQueFw_.AllocTensor<T>();
        GatherProcessUb2DFw(idxTensor, inLocal, outLocalFw, ubAxisInCopyNum);
        inQue_.FreeTensor(inLocal);

        outQueFw_.EnQue(outLocalFw);
        LocalTensor<T> outLocal = outQueFw_.DeQue<T>();
        CopyOut(ubAxisInCopyNum, inIndex, totalOutIdx, outLocal);
        outQueFw_.FreeTensor(outLocal);
    }

    __aicore__ inline void CopyOut(
        uint16_t ubAxisInCopyNum, const uint64_t* inIndex, OutIndicesSet* totalOutIdx, LocalTensor<T>& outLocal)
    {
        uint32_t copyOutNum = ubAxisInCopyNum * tdPtr_->outStride[ubAxis_];
        DataCopyExtParams copyOutParams = {1u, static_cast<uint32_t>(copyOutNum * sizeof(T)), 0, 0, 0};

        // ub切分轴，正向
        totalOutIdx[ubAxis_].outIdx[0] = tdPtr_->leftPad[ubAxis_] + inIndex[ubAxis_];
        totalOutIdx[ubAxis_].count = 1;

        for (int32_t o0 = 0; o0 < totalOutIdx[0].count; o0++) {
            uint64_t o0Offset = totalOutIdx[0].outIdx[o0] * tdPtr_->outStride[0];
            for (int32_t o1 = 0; o1 < totalOutIdx[1].count; o1++) {
                uint64_t o1Offset = totalOutIdx[1].outIdx[o1] * tdPtr_->outStride[1];
                for (int32_t o2 = 0; o2 < totalOutIdx[CONST2].count; o2++) {
                    uint64_t o2Offset = totalOutIdx[CONST2].outIdx[o2] * tdPtr_->outStride[CONST2];
                    for (int32_t o3 = 0; o3 < totalOutIdx[CONST3].count; o3++) {
                        uint64_t o3Offset = totalOutIdx[CONST3].outIdx[o3] * tdPtr_->outStride[CONST3];
                        uint64_t outAddr = o0Offset + o1Offset + o2Offset + o3Offset;
                        DataCopyPad(outputGm_[outAddr], outLocal[BLOCK_NUM], copyOutParams);
                    }
                }
            }
        }
    }

    __aicore__ inline void GenGatherIndex(LocalTensor<RangeType>& idxTensor)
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
        const LocalTensor<RangeType>& idxTensor, LocalTensor<T>& inTensor, LocalTensor<T>& outTensor,
        uint16_t ubAxisInCopyNum)
    {
        __local_mem__ RangeType* idxAddrFw = (__local_mem__ RangeType*)idxTensor.GetPhyAddr();
        __local_mem__ T* inAddr = (__local_mem__ T*)inTensor.GetPhyAddr();
        __local_mem__ T* outAddr = (__local_mem__ T*)outTensor.GetPhyAddr() + BLOCK_NUM;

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
    
    template <HardEvent EVENT>
    __aicore__ inline void SetWaitEvent(HardEvent evt)
    {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(evt));
        SetFlag<EVENT>(eventId);
        WaitFlag<EVENT>(eventId);
    }
};
} // namespace MSD

#endif