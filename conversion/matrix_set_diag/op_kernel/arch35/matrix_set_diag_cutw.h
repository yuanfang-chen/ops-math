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
 * \file matrix_set_diag_cutw.h
 * \brief matrix_set_diag cutw scatter kernel
 */

#ifndef MATRIX_SET_DIAG_CUTW_H
#define MATRIX_SET_DIAG_CUTW_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "matrix_set_diag_tilingdata.h"

namespace MSD {
using namespace AscendC;

template <typename T>
class MatrixSetDiagCutWScatter {
private:
    constexpr static uint32_t ALIGN_NUM = 32 / sizeof(T);
    constexpr static int32_t BUF_NUM = 2; // double buffer

private:
    using RangeType_ = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    using IdxType_ = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    using CastType_ =
        std::conditional_t<sizeof(T) == 1, std::conditional_t<std::is_same_v<T, uint8_t>, uint16_t, int16_t>, T>;

    TPipe* pipe_ = nullptr;
    const MatrixSetDiagTilingData* tdPtr_ = nullptr;
    GlobalTensor<T> inputGm_;
    GlobalTensor<T> diagGm_;
    GlobalTensor<T> outputGm_;

    TQue<QuePosition::VECIN, 1> inQue_;
    TQue<QuePosition::VECIN, 1> diagQue_;

    uint32_t blockIdx_{0};
    uint32_t coreNum_{0};
    uint32_t mergeDimSize_{0}; // 非尾轴合轴后的大小
    uint32_t xRowNum_{0};      // x的行数 Dn-2
    uint32_t xColNum_{0};      // x的列数 Dn-1
    uint32_t diagLen_{0};      // 对角线长度，min(Dn-2, Dn-1)
    uint32_t diagLenAlign_{0};
    uint32_t ubPerCore_{0}; // 单核处理的ubFactor个数
    uint32_t ubPerTail_{0}; // 每个尾轴需要切的ubFactor个数
    uint32_t ubFactor_{0};  // 单核每次处理的尾轴数据个数
    uint32_t ubFactorAlign_{0};

    uint32_t vlLen_ = Ops::Base::GetVRegSize() / sizeof(T);

public:
    __aicore__ inline MatrixSetDiagCutWScatter(TPipe* pipe)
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
        ubPerTail_ = tdPtr_->ubPerTail;
        ubFactor_ = tdPtr_->ubFactor;
        diagLenAlign_ = Ops::Base::CeilAlign(diagLen_, ALIGN_NUM);
        ubFactorAlign_ = Ops::Base::CeilAlign(ubFactor_, ALIGN_NUM);

        // printf("[cutw] Init- coreNum_: %d \n", coreNum_);
        // printf("[cutw] Init- mergeDimSize_: %d \n", mergeDimSize_);
        // printf("[cutw] Init- xRowNum_: %d \n", xRowNum_);
        // printf("[cutw] Init- xColNum_: %d \n", xColNum_);
        // printf("[cutw] Init- diagLen_: %d \n", diagLen_);
        // printf("[cutw] Init- ubPerCore_: %d \n", ubPerCore_);
        // printf("[cutw] Init- ubPerTail_: %d \n", ubPerTail_);
        // printf("[cutw] Init- ubFactor_: %d \n", ubFactor_);
        // printf("[cutw] Init- diagLenAlign_: %d \n", diagLenAlign_);
        // printf("[cutw] Init- ubFactorAlign_: %d \n", ubFactorAlign_);
        // printf("[cutw] Init- vlLen_: %d \n", vlLen_);
        // printf("[cutw] Init- sizeof(T): %d \n", sizeof(T));

        inputGm_.SetGlobalBuffer((__gm__ T*)x);
        diagGm_.SetGlobalBuffer((__gm__ T*)diagonal);
        outputGm_.SetGlobalBuffer((__gm__ T*)y);

        pipe_->InitBuffer(inQue_, BUF_NUM, ubFactorAlign_ * sizeof(T));
        pipe_->InitBuffer(diagQue_, BUF_NUM, diagLenAlign_ * sizeof(T));
    }

    __aicore__ inline void Process()
    {
        uint32_t xOffsetInTail = 0; // 在尾轴的偏移

        uint32_t xOffsetCurCore = 0; // x起始地址
        uint32_t xNum = 0;           // 需要搬运的x个数

        uint32_t diagOffsetCurCore = 0; // diag起始地址
        uint32_t diagNum = 0;           // 需要搬运的diag个数

        uint32_t rowIdxInTail = 0; // 在尾轴范围的行索引
        uint32_t colIdxInTail = 0; // 在尾轴范围的列索引
        for (uint32_t idx = blockIdx_; idx < ubPerTail_ * mergeDimSize_; idx += coreNum_) {
            xOffsetInTail = (idx % ubPerTail_) * ubFactor_;
            xOffsetCurCore = (idx / ubPerTail_) * xRowNum_ * xColNum_ + xOffsetInTail;
            xNum = min(xOffsetCurCore + ubFactor_, (idx / ubPerTail_ + 1) * xRowNum_ * xColNum_) - xOffsetCurCore;

            diagNum = Ops::Base::CeilDiv(xOffsetInTail + xNum, static_cast<uint32_t>(xColNum_ + 1)) -
                      Ops::Base::CeilDiv(
                          xOffsetInTail, static_cast<uint32_t>(xColNum_ + 1)); // x终点地址覆盖的对角线个数 - x起始地址覆盖的对角线个数
            diagOffsetCurCore = (idx / ubPerTail_) * diagLen_ + Ops::Base::CeilDiv(xOffsetInTail, static_cast<uint32_t>(xColNum_ + 1));

            rowIdxInTail = xOffsetInTail / xColNum_;
            colIdxInTail = xOffsetInTail % xColNum_;

            // printf("[cutw] Process: blockIdx: %d -  xOffsetInTail: %d \n", idx, xOffsetInTail);
            // printf("[cutw] Process: blockIdx: %d -  xOffsetCurCore: %d \n", idx, xOffsetCurCore);
            // printf("[cutw] Process: blockIdx: %d -  xNum: %d \n", idx, xNum);
            // printf("[cutw] Process: blockIdx: %d -  diagNum: %d \n", idx, diagNum);
            // printf("[cutw] Process: blockIdx: %d -  diagOffsetCurCore: %d \n", idx, diagOffsetCurCore);
            // printf("[cutw] Process: blockIdx: %d -  rowIdxInTail: %d \n", idx, rowIdxInTail);
            // printf("[cutw] Process: blockIdx: %d -  colIdxInTail: %d \n", idx, colIdxInTail);

            CopyIn(xOffsetCurCore, xNum, diagOffsetCurCore, diagNum);
            Scatter(diagNum, rowIdxInTail, colIdxInTail, xOffsetCurCore, xNum, xOffsetInTail);
            // CopyOut(xOffsetCurCore, xNum);
        }
    }

private:
    // template <typename T, typename U>
    // __aicore__ inline void VFProcessInt8(
    //     __local_mem__ T* diagPtr, __ubuf__ T* xLocalPtr, uint32_t diagNum, uint16_t loopNum, uint16_t processNum, U
    //     indexStart)
    // {
    //     __VEC_SCOPE__
    //     {
    //         MicroAPI::RegTensor<T> diagReg;
    //         MicroAPI::RegTensor<U> indexReg;
    //         MicroAPI::MaskReg mask;

    //         MicroAPI::RegTensor<T> zeroRegInt8;
    //         MicroAPI::RegTensor<T> lowerRegInt8;
    //         MicroAPI::RegTensor<T> higherRegInt8;

    //         for (uint16_t i = 0; i < loopNum; i++) {
    //             mask = MicroAPI::UpadateMask<T>(diagNum);
    //             MicroAPI::LoadAlign(diagReg, diagPtr + i * processNum);

    //             MicroAPI::Duplicate(zeroRegInt8, (T)0 );
    //             MicroAPI::Interleave(lowerRegInt8, higherRegInt8, diagReg, zeroRegInt8);

    //             MicroAPI::Arange(indexReg, i * processNum);
    //             MicroAPI::Muls(indexReg, indexReg, xColNum_ + 1, mask);
    //             MicroAPI::Adds(indexReg, indexReg, indexStart, mask);
    //             MicroAPI::Scatter(xLocalPtr, diagReg, indexReg, mask);
    //         }
    //     }
    // }

    __aicore__ inline void VFProcess(
        __local_mem__ T* diagPtr, __ubuf__ T* xLocalPtr, uint32_t diagNum, uint16_t loopNum, uint16_t processNum,
        IdxType_ indexStart)
    {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T> diagReg;
            MicroAPI::RegTensor<T> diagCastReg;
            MicroAPI::RegTensor<RangeType_> indexReg;
            MicroAPI::MaskReg mask;
            for (uint16_t i = 0; i < loopNum; i++) {
                mask = MicroAPI::UpdateMask<T>(diagNum);
                MicroAPI::LoadAlign(diagReg, diagPtr + i * processNum);

                MicroAPI::Arange(indexReg, i * processNum);
                MicroAPI::Muls(indexReg, indexReg, xColNum_ + 1, mask);
                MicroAPI::Adds(indexReg, indexReg, indexStart, mask);
                if constexpr (sizeof(T) != sizeof(int8_t)){
                    MicroAPI::Scatter(xLocalPtr, diagReg, (MicroAPI::RegTensor<IdxType_>&)indexReg, mask);
                }else{
                    MicroAPI::UnPack((MicroAPI::RegTensor<CastType_>&)diagCastReg, diagReg);
                    MicroAPI::Scatter(xLocalPtr, diagCastReg, (MicroAPI::RegTensor<IdxType_>&)indexReg, mask);
                }
            }
        }
    }
    __aicore__ inline void Scatter(uint32_t diagNum, uint32_t rowIdxInTail, uint32_t colIdxInTail, const uint32_t yAddr, uint32_t yNum, const uint32_t offsetInTail)
    {
        LocalTensor<T> xLocal = inQue_.DeQue<T>();
        LocalTensor<T> diagLocal = diagQue_.DeQue<T>();
        uint16_t loopNum = Ops::Base::CeilDiv(diagNum, static_cast<uint32_t>(vlLen_));

        // 构建index
        uint32_t indexStart = 0;
        if (rowIdxInTail >= colIdxInTail) {
            // 在下三角或对角线上
            indexStart = rowIdxInTail * xColNum_ + rowIdxInTail;
        } else {
            // 在上三角
            indexStart = (rowIdxInTail + 1) * xColNum_ + rowIdxInTail + 1;
        }
        uint32_t vlLen = vlLen_;
        if constexpr (sizeof(T) == sizeof(int8_t)) {
            diagNum = diagNum * 2;
            loopNum = loopNum * 2;
            vlLen = vlLen / 2;
        }else{
            // printf("[cutw] Scatter - blockIdx_: %d 未进入uint8\n", blockIdx_);
        }
        // printf("[cutw] Scatter - blockIdx_: %d, xLocal.size(): %d\n", blockIdx_, xLocal.GetSize());
        // printf("[cutw] Scatter - blockIdx_: %d, diagLocal.size(): %d\n", blockIdx_, diagLocal.GetSize());

        // printf("[cutw] Scatter - blockIdx_: %d, diagNum: %d\n", blockIdx_, diagNum);
        // printf("[cutw] Scatter - blockIdx_: %d, loopNum: %d\n", blockIdx_, loopNum);
        // printf("[cutw] Scatter - blockIdx_: %d, vlLen: %d\n", blockIdx_, vlLen);
        // printf("[cutw] Scatter - blockIdx_: %d, indexStart: %d\n", blockIdx_, indexStart);
        // printf("[cutw] Scatter - blockIdx_: %d, indexStart in xLocal: %d\n", blockIdx_, indexStart - offsetInTail);

        auto* diagPtr = (__local_mem__ T*)diagLocal.GetPhyAddr();
        auto *xLocalPtr = (__local_mem__ T *)xLocal.GetPhyAddr();
        VFProcess(diagPtr, xLocalPtr, diagNum, loopNum, vlLen, indexStart - offsetInTail);

        // 同步
        SetWaitEvent<HardEvent::V_MTE3>(HardEvent::V_MTE3);
        DataCopyExtParams yCopyInParams = {1u, static_cast<uint32_t>(yNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(outputGm_[yAddr], xLocal, yCopyInParams);

        inQue_.FreeTensor(xLocal);
        diagQue_.FreeTensor(diagLocal);
        
    }

    __aicore__ inline void CopyIn(const uint32_t xAddr, uint32_t xNum, const uint32_t diagAddr, uint32_t diagNum)
    {
        LocalTensor<T> xLocal = inQue_.AllocTensor<T>();
        DataCopyPadExtParams<T> xPadParams{false, 0, static_cast<uint8_t>(Ops::Base::CeilAlign(xNum, ALIGN_NUM) - xNum), 0};
        DataCopyExtParams xCopyInParams = {1u, static_cast<uint32_t>(xNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(xLocal, inputGm_[xAddr], xCopyInParams, xPadParams);
        inQue_.EnQue(xLocal);

        LocalTensor<T> diagLocal = diagQue_.AllocTensor<T>();
        DataCopyPadExtParams<T> diagPadParams{false, 0, static_cast<uint8_t>(Ops::Base::CeilAlign(diagNum, ALIGN_NUM) - diagNum), 0};
        DataCopyExtParams diagCopyInParams = {1u, static_cast<uint32_t>(diagNum * sizeof(T)), 0, 0, 0};
        DataCopyPad(diagLocal, diagGm_[diagAddr], diagCopyInParams, diagPadParams);
        diagQue_.EnQue(diagLocal);
    }

    // __aicore__ inline void CopyOut(const uint32_t yAddr, uint32_t yNum)
    // {
    //     DataCopyExtParams yCopyInParams = {1u, static_cast<uint32_t>(yNum * sizeof(T)), 0, 0, 0};
    //     DataCopyPad(outputGm_[yAddr], yLocal, yCopyInParams);
    //     inQue_.FreeTensor(xLocal);
    // }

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