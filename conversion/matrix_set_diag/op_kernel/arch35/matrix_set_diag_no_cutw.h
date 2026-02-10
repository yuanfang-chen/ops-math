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
 * \file matrix_set_diag_no_cutw.h
 * \brief
 */

#ifndef ASCENDC_MATRIX_SET_DIAG_NO_CUTW_H_
#define ASCENDC_MATRIX_SET_DIAG_NO_CUTW_H_

#include "kernel_operator.h"
#include "matrix_set_diag_tilingdata.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace MSD {
using namespace AscendC;

template <typename T>
class MatrixSetDiagNoCutWScatter {
private:
    constexpr static int32_t BUF_NUM = 2; // double buffer
    constexpr static uint32_t ALIGN_NUM = 32 / sizeof(T);

private:
    using RangeType_ = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    using IdxType_ = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    using CastType_ =
        std::conditional_t<sizeof(T) == 1, std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t, int16_t>, T>;
    TPipe* pipe_ = nullptr;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> diagonalGm_;
    GlobalTensor<T> outputGm_;

    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECIN, 1> diagQue_;
    TQue<QuePosition::VECOUT, 1> outQue_;
    
    int32_t vlLen_ = Ops::Base::GetVRegSize() / sizeof(T);
    int32_t blockIdx_{0};

    // tiling params
    const MatrixSetDiagTilingData* tdPtr_ = nullptr;
    uint32_t coreNum_{0};
    uint32_t mergeDimSize_{0};
    uint32_t xRowNum_{0};
    uint32_t xColNum_{0};
    uint32_t diagLen_{0};
    uint32_t ubPerCore_{0};
    uint32_t tailAxisDataSize_{0};
    uint32_t ubFactor_{0};
 

public:
    __aicore__ inline MatrixSetDiagNoCutWScatter(TPipe* pipe)
    {
        pipe_ = pipe;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR diagonal, GM_ADDR y, const MatrixSetDiagTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();
        tdPtr_ = tilingData;
        coreNum_ = tdPtr_->coreNum;
        mergeDimSize_ = tdPtr_->mergeDimSize;
        xRowNum_ = tdPtr_->xRowNum;
        xColNum_ = tdPtr_->xColNum;
        diagLen_ = tdPtr_->diagLen;
        ubPerCore_ = tdPtr_->ubPerCore;
        tailAxisDataSize_ = tdPtr_->tailAxisDataSize;
        ubFactor_ = tdPtr_->ubFactor;

        inputGm_.SetGlobalBuffer((__gm__ T*)x);
        diagonalGm_.SetGlobalBuffer((__gm__ T*)diagonal);
        outputGm_.SetGlobalBuffer((__gm__ T*)y);

        pipe_->InitBuffer(inQue_, BUF_NUM, Ops::Base::CeilAlign(ubFactor_*tailAxisDataSize_, ALIGN_NUM));
        pipe_->InitBuffer(diagQue_, BUF_NUM, Ops::Base::CeilAlign(ubFactor_*diagLen_, ALIGN_NUM));
        pipe_->InitBuffer(outQue_, BUF_NUM, Ops::Base::CeilAlign(ubFactor_*tailAxisDataSize_, ALIGN_NUM));
    }

    __aicore__ inline void Process()
    {
        // 计算当前块的起始索引
        uint32_t startIdx = blockIdx_;
        // 计算当前块的结束索引
        uint32_t endIdx = mergeDimSize_ / ubFactor_;

        uint32_t curMergeDimIdx = 0;
        uint32_t curMergeDimIdxEnd = 0;
        uint32_t copyInNum = 0;
        uint32_t diagNum = 0;

        for (uint32_t idx = startIdx; idx < endIdx; idx += coreNum_){
            curMergeDimIdx = idx * ubFactor_;
            curMergeDimIdxEnd = min(curMergeDimIdx + ubFactor_, mergeDimSize_);
            copyInNum = (curMergeDimIdxEnd - curMergeDimIdx) * tailAxisDataSize_;
            diagNum = diagLen_ * (curMergeDimIdxEnd - curMergeDimIdx);
            CopyIn(curMergeDimIdx, curMergeDimIdxEnd, copyInNum, diagNum);
            LocalTensor<T> inLocal = inQue_.DeQue<T>();
            LocalTensor<T> diagLocal = diagQue_.DeQue<T>();
            auto *xLocalPtr = (__local_mem__ T *)inLocal.GetPhyAddr();
            auto *diagPtr = (__local_mem__ T *)diagLocal.GetPhyAddr();
            VFProcess(xLocalPtr, diagPtr, diagNum, Ceil(diagNum, vlLen_));
            diagQue_.FreeTensor(diagLocal);
            outQue_.EnQue(inLocal);
            CopyOut(curMergeDimIdx, copyInNum);
            inQue_.FreeTensor(inLocal);
        }

    }

    __aicore__ inline void CopyIn(const uint32_t curMergeDimIdx, const uint32_t curMergeDimIdxEnd, const uint32_t copyInNum, const uint32_t diagNum)
    {

        LocalTensor<T> inLocal = inQue_.AllocTensor<T>();
        LocalTensor<T> diagLocal = diagQue_.AllocTensor<T>();

        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyExtParams copyInParams = {1u, static_cast<uint32_t>(copyInNum * sizeof(T)), 0, 0, 0};
        DataCopyExtParams diagParams = {1u, static_cast<uint32_t>(diagNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(inLocal, inputGm_[curMergeDimIdx], copyInParams, padParams);
        DataCopyPad(diagLocal, diagonalGm_[curMergeDimIdx], diagParams, padParams);
        inQue_.EnQue(inLocal);
        diagQue_.EnQue(diagLocal);
    }

    __aicore__ inline void VFProcess(__local_mem__ T *xLocalPtr, __local_mem__ T *diagPtr, uint32_t diagNum, uint16_t loopNum)
    {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T> diagReg;
            MicroAPI::RegTensor<RangeType_> indexReg;
            MicroAPI::RegTensor<RangeType_> offsetReg1;
            MicroAPI::RegTensor<RangeType_> offsetReg2;
            MicroAPI::RegTensor<T> diagCastReg;
            MicroAPI::MaskReg mask;
            for (uint16_t i = 0; i < loopNum; i++) {
                mask = MicroAPI::UpdateMask<T>(diagNum);
                MicroAPI::LoadAlign(diagReg, diagPtr + i * vlLen_);
                MicroAPI::Arange(indexReg, static_cast<RangeType_>(i * vlLen_));
                MicroAPI::Duplicate(offsetReg1, diagLen_);
                // 找到尾轴的索引
                MicroAPI::Div(offsetReg1, indexReg, offsetReg1, mask);
                // 找到在尾轴中的相对索引
                MicroAPI::Muls(offsetReg2, offsetReg1, diagLen_, mask);
                MicroAPI::Sub(offsetReg2, indexReg, offsetReg2, mask);

                MicroAPI::Muls(indexReg, offsetReg2, xColNum_ + 1, mask);
                MicroAPI::Muls(offsetReg1, offsetReg1 , xColNum_ * xRowNum_, mask);
                MicroAPI::Add(indexReg, indexReg, offsetReg1, mask);
                // 判断
                if constexpr (sizeof(T) != sizeof(int8_t)) {
                    MicroAPI::Scatter(xLocalPtr, diagReg, (MicroAPI::RegTensor<IdxType_> &)indexReg, mask);
                } else {
                    MicroAPI::UnPack((MicroAPI::RegTensor<CastType_> &)diagCastReg, diagReg);
                    MicroAPI::Scatter(xLocalPtr, diagCastReg, (MicroAPI::RegTensor<IdxType_> &)indexReg, mask);
                }
            }
        }
    }

    __aicore__ inline void CopyOut(const uint32_t curMergeDimIdx, const uint32_t copyInNum)
    {
        DataCopyExtParams copyInParams = {1u, static_cast<uint32_t>(copyInNum * sizeof(T)), 0, 0, 0};
        LocalTensor<T> outLocal = outQue_.DeQue<T>();
        DataCopyPad(outputGm_[curMergeDimIdx], outLocal, copyInParams);
        outQue_.FreeTensor(outLocal);
    }

};
} // namespace MSD

#endif // ASCENDC_MATRIX_SET_DIAG_NO_CUTW_H_