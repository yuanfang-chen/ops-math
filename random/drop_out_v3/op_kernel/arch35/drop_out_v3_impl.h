/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DROP_OUT_V3_IMPL_H
#define DROP_OUT_V3_IMPL_H

#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include "../../random_common/arch35/random_kernel_base.h"
namespace DropOutV3 {
using namespace AscendC;
using namespace RandomKernelBase;
using Ops::Base::CeilAlign;

template <typename T, typename U>
class DropOutV3Impl : public RandomKernelBaseOp {
public:
    __aicore__ inline DropOutV3Impl(TPipe* pipe, const RandomUnifiedTilingDataStruct* __restrict tilingData)
        : RandomKernelBaseOp(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR noiseShape, GM_ADDR p, GM_ADDR seed, GM_ADDR offset, GM_ADDR y, GM_ADDR mask);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t loopIdx, uint32_t dataCount);
    __aicore__ inline void Compute(uint32_t loopIdx, uint32_t dataCount);
    __aicore__ inline void CopyOut(uint32_t loopIdx, uint32_t dataCount);
    __aicore__ inline void DoDropMask(LocalTensor<T> ubOutput, LocalTensor<T> ubInput, uint32_t loopIdx, uint32_t dataCount);
    __aicore__ inline void Uint32ToFloat(uint32_t dataCount);
    __aicore__ inline void CompareMask(uint32_t dataCount);

private:
    TPipe *pipe_;
    constexpr static int64_t bufferNum_ = 2;
    constexpr static uint64_t RESULT_ELEMENT_CNT = 4;
    constexpr static float CURAND_2POW32_INV = 2.3283064365386963e-10;
    constexpr static float COEFF_2POW32_INV = 2.0f;
    constexpr static uint32_t gainCoeff = 2;
    constexpr static int64_t DOUBLE_UB_RATIO = 2;

    constexpr static uint32_t byteBitRatio = 8;
    constexpr static uint32_t ONCE_ALGN_NUM_INT32 = 8;
    constexpr static uint64_t ONCE_ALGN_NUM_BYTE_256 = 256;

    TQue<QuePosition::VECIN, bufferNum_> xInputQueue_;
    TQue<QuePosition::VECOUT, bufferNum_> yOutputQueue_;
    TBuf<QuePosition::VECCALC> philoxQueBuf_;
    TBuf<QuePosition::VECCALC> shareCommonBuf_;
    TBuf<QuePosition::VECCALC> floatDataBuf_;

    GlobalTensor<T> xInputGm_;
    GlobalTensor<U> probInputGm_;
    GlobalTensor<T> yOutputGm_;
    GlobalTensor<uint8_t> maskOutputGm_;

    float prob_ = 0.0f;
    bool isPadding_ = false;
    uint64_t rightPadding_ = 0;
    uint64_t blockOffset_ = 0;
    
    static constexpr MicroAPI::CastTrait castTrait = {
        MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::UNKNOWN,
        MicroAPI::MaskMergeMode::ZEROING,
        AscendC::RoundMode::CAST_RINT
    };
};

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Init(
    GM_ADDR x, GM_ADDR noiseShape, GM_ADDR p, GM_ADDR seed, GM_ADDR offset, GM_ADDR y, GM_ADDR mask)
{
    VarsInit();

    xInputGm_.SetGlobalBuffer((__gm__ T*)x);
    probInputGm_.SetGlobalBuffer((__gm__ U*)p);
    yOutputGm_.SetGlobalBuffer((__gm__ T*)y);
    maskOutputGm_.SetGlobalBuffer((__gm__ uint8_t*)mask);

    pipe_->InitBuffer(xInputQueue_, bufferNum_, CeilAlign(tiling_->singleBufferSize * sizeof(T), ONCE_ALGN_NUM_BYTE_256));
    pipe_->InitBuffer(yOutputQueue_, bufferNum_, CeilAlign(tiling_->singleBufferSize * sizeof(float), ONCE_ALGN_NUM_BYTE_256));
    pipe_->InitBuffer(philoxQueBuf_, CeilAlign(tiling_->singleBufferSize * sizeof(uint32_t), ONCE_ALGN_NUM_BYTE_256));
    pipe_->InitBuffer(shareCommonBuf_, tiling_->sharedTmpBufSize * sizeof(uint8_t) / DOUBLE_UB_RATIO);
    pipe_->InitBuffer(floatDataBuf_, CeilAlign(tiling_->singleBufferSize * sizeof(float), ONCE_ALGN_NUM_BYTE_256));

    U currProb = probInputGm_.GetValue(0);
    if constexpr (AscendC::IsSameType<U, half>::value) {
        prob_ = static_cast<float>(currProb);
    } else if constexpr (AscendC::IsSameType<U, float>::value) {
        prob_ = static_cast<U>(currProb);
    } else if constexpr (AscendC::IsSameType<U, bfloat16_t>::value) {
        prob_ = AscendC::ToFloat(currProb);
    }
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Process()
{
    if (blockIdx_ > tiling_->usedCoreNum) {
        return;
    }
    blockOffset_ = tiling_->normalCoreProNum * blockIdx_;
    auto groupCnt = Ops::Base::CeilDiv(blockOffset_, RESULT_ELEMENT_CNT);
    Skip(groupCnt);

    for (int64_t idx = 0; idx < ubRepeatimes_; idx++) {
        uint64_t philoxNumPro = idx == (ubRepeatimes_ - 1) ? curCoreProNum_ - (ubRepeatimes_ - 1) * tiling_->singleBufferSize : tiling_->singleBufferSize;
        CopyIn(idx, philoxNumPro);
        Compute(idx, philoxNumPro);
        CopyOut(idx, philoxNumPro);
        groupCnt = Ops::Base::CeilDiv(philoxNumPro, RESULT_ELEMENT_CNT);
        Skip(groupCnt);
    }
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::CopyIn(uint32_t loopIdx, uint32_t dataCount)
{
    LocalTensor<T> xInputUb = xInputQueue_.AllocTensor<T>();
    if (dataCount * sizeof(T) % 32) {
        isPadding_ = true;
        rightPadding_ = ONCE_ALGN_NUM_INT32 - dataCount % ONCE_ALGN_NUM_INT32;
    }
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(1), static_cast<uint32_t>(dataCount * sizeof(T)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams{
        isPadding_, static_cast<uint8_t>(0), static_cast<uint8_t>(rightPadding_), static_cast<T>(0)};
    DataCopyPad(xInputUb, xInputGm_[blockOffset_ + loopIdx * tiling_->singleBufferSize], copyParams, padParams);
    xInputQueue_.EnQue(xInputUb);
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Uint32ToFloat(uint32_t dataCount)
{
    LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
    __ubuf__ int64_t* ubPhilox = (__ubuf__ int64_t*)philoxRes.GetPhyAddr();

    LocalTensor<float> caluData = floatDataBuf_.Get<float>();
    uint32_t countAlign256 = CeilAlign<uint64_t>(dataCount, ONCE_ALGN_NUM_BYTE_256);
    AscendC::Duplicate(caluData, static_cast<float>(1.0), countAlign256);
    __ubuf__ float* ubOut = (__ubuf__ float*)caluData.GetPhyAddr();

    uint32_t vfLen = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint32_t repeatTimes = Ops::Base::CeilDiv(dataCount, vfLen);

    uint32_t sReg1 = static_cast<uint32_t>(dataCount) * gainCoeff;
    float sReg3 = static_cast<float>(CURAND_2POW32_INV);
    float sReg4 = static_cast<float>(CURAND_2POW32_INV / COEFF_2POW32_INV);
    int32_t offset = static_cast<int32_t>(vfLen);
    uint32_t offsetCoeff = offset / gainCoeff;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int64_t> vReg0;
        MicroAPI::RegTensor<float> vReg1;
        MicroAPI::RegTensor<float> vReg2;
        MicroAPI::RegTensor<float> vReg3;
        MicroAPI::MaskReg mask;

        for (uint16_t i = 0; i < static_cast<uint16_t>(repeatTimes); ++i) {
            mask = MicroAPI::UpdateMask<int32_t>(sReg1);
            MicroAPI::DataCopy<int64_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::LoadDist::DIST_UNPACK_B32>(
                vReg0, ubPhilox, offsetCoeff);
            MicroAPI::Cast<float, int64_t, castTrait>(vReg1, vReg0, mask);
            MicroAPI::Muls<float, float, MicroAPI::MaskMergeMode::ZEROING>(vReg2, vReg1, sReg3, mask);
            MicroAPI::Adds<float, float, MicroAPI::MaskMergeMode::ZEROING>(vReg3, vReg2, sReg4, mask);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE, MicroAPI::StoreDist::DIST_PACK_B64>(
                ubOut, vReg3, offset, mask);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::CompareMask(uint32_t dataCount)
{
    LocalTensor<float> caluData = floatDataBuf_.Get<float>();
    LocalTensor<uint8_t> maskOutputUb = philoxQueBuf_.Get<uint8_t>();
    uint32_t countAlign256 = CeilAlign<uint64_t>(dataCount, ONCE_ALGN_NUM_BYTE_256);
    AscendC::CompareScalar(maskOutputUb, caluData, static_cast<float>(prob_), CMPMODE::LE, countAlign256);
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::DoDropMask(LocalTensor<T> yOutputUb, LocalTensor<T> xInputUb, uint32_t loopIdx, uint32_t dataCount)
{   
    LocalTensor<uint8_t> apiTmpBuffer = shareCommonBuf_.Get<uint8_t>();
    LocalTensor<uint8_t> maskOutputUb = philoxQueBuf_.Get<uint8_t>();

    DropOutShapeInfo dropOutShapeInfo;
    dropOutShapeInfo.firstAxis = 1;
    dropOutShapeInfo.srcLastAxis = dataCount;
    dropOutShapeInfo.maskLastAxis = CeilAlign<uint64_t>(dataCount, ONCE_ALGN_NUM_BYTE_256) / byteBitRatio;

    AscendC::DropOut<T, false, 4>(yOutputUb, xInputUb, maskOutputUb, apiTmpBuffer, prob_, dropOutShapeInfo);
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::Compute(uint32_t loopIdx, uint32_t dataCount)
{
    LocalTensor<T> xInputUb = xInputQueue_.DeQue<T>();
    LocalTensor<T> yOutputUb = yOutputQueue_.AllocTensor<T>();
    LocalTensor<uint32_t> philoxRes = philoxQueBuf_.Get<uint32_t>();
    GenRandomSIMD(philoxRes, dataCount);
    Uint32ToFloat(dataCount);
    CompareMask(dataCount);
    DoDropMask(yOutputUb, xInputUb, loopIdx, dataCount);
    yOutputQueue_.EnQue<T>(yOutputUb);
    xInputQueue_.FreeTensor(xInputUb);
}

template <typename T, typename U>
__aicore__ inline void DropOutV3Impl<T, U>::CopyOut(uint32_t loopIdx, uint32_t dataCount)
{
    LocalTensor<T> yOutputUb = yOutputQueue_.DeQue<T>();
    RandomKernelBase::CopyOut<T>(
        yOutputUb, yOutputGm_, 1, dataCount * sizeof(T), blockOffset_ + loopIdx * tiling_->singleBufferSize);
    yOutputQueue_.FreeTensor(yOutputUb);
    event_t eventVMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventVMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventVMTE3);
    LocalTensor<uint8_t> maskOutputUb = philoxQueBuf_.Get<uint8_t>();
    RandomKernelBase::CopyOut<uint8_t>(
        maskOutputUb, maskOutputGm_, 1, Ops::Base::CeilDiv(dataCount, byteBitRatio) * sizeof(uint8_t),
        (blockOffset_ + loopIdx * tiling_->singleBufferSize) / byteBitRatio);
    event_t eventMTE3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMTE3V);
    WaitFlag<HardEvent::MTE3_V>(eventMTE3V);
}
} // namespace DropOutV3
#endif // DROP_OUT_V3_IMPL_H
