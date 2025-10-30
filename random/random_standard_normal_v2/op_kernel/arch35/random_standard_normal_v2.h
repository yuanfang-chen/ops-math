/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace RandomStandardNormalV2 {
using namespace AscendC;

constexpr uint16_t BUFFER_NUM = 2;
constexpr uint16_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();
constexpr uint16_t KEY_SIZE = 2;
constexpr uint16_t COUNTER_SIZE = 4;
constexpr uint16_t RESULT_ELEMENT_CNT = 4;
constexpr uint32_t INT32_ONE_REPEAT = Ops::Base::GetVRegSize() / sizeof(int32_t);
constexpr uint16_t DOUBLE_UNIFORM_RESULT = 2;
constexpr float DOUBLE_MULTIPLE = 2.0f;
constexpr float PI = 3.14159265358979323846f;
constexpr uint64_t K_Reserved_Per_Output = 256;
constexpr uint32_t RIGHT_SHIFT = 32;

template <typename T, typename OFFSET_T>
class RandomStandardNormalV2Op {
public:
    __aicore__ inline RandomStandardNormalV2Op(
        TPipe* pipe, const RandomStandardNormalV2TilingData4RegBase* __restrict tilingData)
        : pipe_(pipe), tiling_(tilingData){};
    __aicore__ inline void Init(GM_ADDR offset, GM_ADDR y, GM_ADDR count);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitKeyAndCounter();
    __aicore__ inline uint32_t ROUND_UP32(const uint32_t x) const;
    __aicore__ inline void Skip(const int64_t count);
    __aicore__ inline void BoxMullerFloat(LocalTensor<float>& yOutputTmp, const uint32_t calCount);
    __aicore__ inline void BoxMullerMul(LocalTensor<float>& yOutputTmp, const uint32_t calCount);
    __aicore__ inline void DataTypeHandle(const uint32_t calCount);
    __aicore__ inline void CopyOut();

private:
    TPipe* pipe_;
    const RandomStandardNormalV2TilingData4RegBase* tiling_;

    GlobalTensor<OFFSET_T> offsetGm_;
    GlobalTensor<T> outputGm_;
    GlobalTensor<OFFSET_T> countGm_;
    TBuf<QuePosition::VECCALC> philoxQueBuf_;
    TBuf<QuePosition::VECCALC> philoxQueBufY_;
    TBuf<QuePosition::VECCALC> uniformResult_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;

    int64_t blockNum_ = 0;
    int64_t blockFactor_ = 0;
    int64_t ubFactor_ = 0;
    int64_t tailUbFactor_ = 0;
    int64_t blockIdx_ = 0;
    int64_t currUbTilingSize_ = 0;
    int64_t blockOffSet_ = 0;
    int64_t curOffSet_ = 0;
    int64_t ubLoopCnt_ = 0;
    uint32_t key_[KEY_SIZE] = {0};
    uint32_t counter_[COUNTER_SIZE] = {0};

    static constexpr MicroAPI::CastTrait castTraitTf = {
        MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT, MicroAPI::MaskMergeMode::ZEROING};
};

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::Init(GM_ADDR offset, GM_ADDR y, GM_ADDR count)
{
    blockIdx_ = GetBlockIdx();
    blockNum_ = GetBlockNum();
    blockOffSet_ = blockIdx_ * tiling_->perCoreHandleRandom;
    if (blockIdx_ == blockNum_ - 1) {
        blockFactor_ =  tiling_->tailBlockFactor;
        tailUbFactor_ = tiling_->tailBlockTailUbFactor;
    } else {
        blockFactor_ =  tiling_->blockFactor;
        tailUbFactor_ = tiling_->tailUbFactor;
    }
    ubFactor_ = tiling_->ubFactor;
    
    offsetGm_.SetGlobalBuffer((__gm__ OFFSET_T*)offset);
    outputGm_.SetGlobalBuffer((__gm__ T*)y);
    pipe_->InitBuffer(philoxQueBuf_, ubFactor_ * sizeof(float));
    pipe_->InitBuffer(philoxQueBufY_, ubFactor_ * sizeof(float));
    pipe_->InitBuffer(uniformResult_, ubFactor_ * sizeof(float));
    pipe_->InitBuffer(outQue_, BUFFER_NUM, ubFactor_ * sizeof(float));
}

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::InitKeyAndCounter()
{
    key_[0] = static_cast<uint32_t>(tiling_->seed);
    key_[1] = static_cast<uint32_t>(tiling_->seed >> RIGHT_SHIFT);
    counter_[2] = static_cast<uint32_t>(tiling_->seed2);
    counter_[3] = static_cast<uint32_t>(tiling_->seed2 >> RIGHT_SHIFT);
}

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::Process()
{
    if (blockIdx_ > blockNum_) {
        return;
    }

    InitKeyAndCounter();

    if (offsetGm_(0) > 0) {
        Skip(offsetGm_(0));
    }

    int64_t groupCnt = blockOffSet_ / RESULT_ELEMENT_CNT;
    Skip(groupCnt);
    for (auto idx = 0; idx < blockFactor_; idx++) {
        currUbTilingSize_ = ubFactor_;
        if (idx == blockFactor_ - 1) {
            currUbTilingSize_ = tailUbFactor_;
        }
        curOffSet_ = blockOffSet_ + idx * ubFactor_;
        LocalTensor<float> yOutputTmp = uniformResult_.Get<float>();
        uint16_t uniformResCount = Ops::Base::CeilAlign(currUbTilingSize_, static_cast<OFFSET_T>(DOUBLE_UNIFORM_RESULT));
        PhiloxRandom<10>(
            yOutputTmp, {key_[0], key_[1]}, {counter_[0], counter_[1], counter_[2], counter_[3]}, uniformResCount);
        BoxMullerFloat(yOutputTmp, uniformResCount);
        BoxMullerMul(yOutputTmp, uniformResCount);
        DataTypeHandle(currUbTilingSize_);
        CopyOut();
        groupCnt = currUbTilingSize_ / RESULT_ELEMENT_CNT;
        Skip(groupCnt);
    }
    SyncAll();
    
    if (blockIdx_ == blockNum_ - 1) {
        offsetGm_(0) = offsetGm_(0) + tiling_->shapeSize * K_Reserved_Per_Output;
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_ATOMIC>(offsetGm_);
    }
}

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::Skip(const int64_t count)
{
    const uint32_t countLo = static_cast<uint32_t>(count);
    uint32_t countHi = static_cast<uint32_t>(count >> RIGHT_SHIFT);

    counter_[0] += countLo;
    if (counter_[0] < countLo) {
        ++countHi;
    }
    counter_[1] += countHi;
    if (counter_[1] < countHi) {
        if (++counter_[2] == 0) {
            ++counter_[3];
        }
    }
}

/*
 *  Formula: Box-Muller
 *   X = sqrt(-2 * ln(U1)) * cos(2 * PI * U2)
 *   Y = sqrt(-2 * ln(U1)) * sin(2 * PI * U2)
 */
template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::BoxMullerFloat(
    LocalTensor<float>& yOutputTmp, const uint32_t calCount)
{
    __ubuf__ float* uniformRes = (__ubuf__ float*)yOutputTmp.GetPhyAddr();
    LocalTensor<float> v1Result = philoxQueBuf_.Get<float>();
    LocalTensor<float> u2Result = philoxQueBufY_.Get<float>();
    __ubuf__ float* ubV1Out = (__ubuf__ float*)v1Result.GetPhyAddr();
    __ubuf__ float* ubU2Out = (__ubuf__ float*)u2Result.GetPhyAddr();
    uint32_t repeatTimes = Ops::Base::CeilDiv(calCount / DOUBLE_UNIFORM_RESULT, static_cast<uint32_t>(INT32_ONE_REPEAT));
    uint32_t sreg1 = calCount;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vreg0;
        MicroAPI::RegTensor<float> vreg1;
        MicroAPI::RegTensor<float> vreg2;
        MicroAPI::RegTensor<float> vreg3;
        MicroAPI::RegTensor<float> vreg4;
        MicroAPI::RegTensor<float> vreg5;
        MicroAPI::RegTensor<float> vreg6;
        MicroAPI::MaskReg mask;

        float epsScalar = 1.0e-7f;
        float doublePiScalar = DOUBLE_MULTIPLE * PI;
        int32_t offset = static_cast<int32_t>(INT32_ONE_REPEAT);
        for (uint16_t i = 0; i < static_cast<uint16_t>(repeatTimes); ++i) {
            mask = MicroAPI::UpdateMask<float>(sreg1);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_DINTLV_B32>(
                vreg0, vreg1, uniformRes + i * offset * DOUBLE_UNIFORM_RESULT);
            MicroAPI::Maxs(vreg2, vreg0, epsScalar, mask);
            MicroAPI::Ln(vreg3, vreg2, mask);
            MicroAPI::Muls(vreg4, vreg1, doublePiScalar, mask);
            MicroAPI::Muls(vreg5, vreg3, -DOUBLE_MULTIPLE, mask);
            MicroAPI::Sqrt(vreg6, vreg5, mask);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(ubV1Out, vreg4, offset, mask);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(ubU2Out, vreg6, offset, mask);
        }
    }
}

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::BoxMullerMul(LocalTensor<float>& yOutputTmp, const uint32_t calCount)
{
    LocalTensor<float> v1Result = philoxQueBuf_.Get<float>();
    LocalTensor<float> u2Result = philoxQueBufY_.Get<float>();
    LocalTensor<float> yOutput = outQue_.AllocTensor<float>();

    Cos<float, false>(yOutputTmp, v1Result);
    Sin<float, false>(yOutput, v1Result);
    uint32_t repeatTimes = Ops::Base::CeilDiv(calCount / DOUBLE_UNIFORM_RESULT, static_cast<uint32_t>(INT32_ONE_REPEAT));

    __ubuf__ float* ubSinResult = (__ubuf__ float*)yOutput.GetPhyAddr();
    __ubuf__ float* ubCosResult = (__ubuf__ float*)yOutputTmp.GetPhyAddr();
    __ubuf__ float* ubU2Result = (__ubuf__ float*)u2Result.GetPhyAddr();
    __ubuf__ float* ubOut = (__ubuf__ float*)v1Result.GetPhyAddr();

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<float> vreg0;
        MicroAPI::RegTensor<float> vreg1;
        MicroAPI::RegTensor<float> vreg2;
        MicroAPI::RegTensor<float> vreg3;
        MicroAPI::RegTensor<float> vreg4;
        MicroAPI::RegTensor<float> vreg5;
        MicroAPI::MaskReg mask;

        uint32_t sreg1 = static_cast<uint32_t>(calCount);
        int32_t offset = static_cast<int32_t>(INT32_ONE_REPEAT);
        for (uint16_t i = 0; i < static_cast<uint16_t>(repeatTimes); ++i) {
            mask = MicroAPI::UpdateMask<float>(sreg1);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vreg0, ubSinResult, offset);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vreg1, ubCosResult, offset);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(vreg2, ubU2Result, offset);

            MicroAPI::Mul(vreg3, vreg0, vreg2, mask);
            MicroAPI::Mul(vreg4, vreg1, vreg2, mask);

            MicroAPI::DataCopy<int32_t, MicroAPI::StoreDist::DIST_INTLV_B32>(
                reinterpret_cast<__ubuf__ int32_t*>(ubOut + i * offset * DOUBLE_UNIFORM_RESULT),
                (MicroAPI::RegTensor<int32_t>&)(vreg3), (MicroAPI::RegTensor<int32_t>&)(vreg4), mask);
        }
    }
    outQue_.EnQue(yOutput);
    yOutput = outQue_.DeQue<float>();
    outQue_.FreeTensor(yOutput);
}

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::DataTypeHandle(const uint32_t calCount)
{
    LocalTensor<float> normalFloatResult = philoxQueBuf_.Get<float>();
    LocalTensor<T> yOutput = outQue_.AllocTensor<T>();
    if constexpr (AscendC::IsSameType<T, float>::value) {
        DataCopy(yOutput, normalFloatResult, ROUND_UP32(calCount));
    } else if constexpr (AscendC::IsSameType<T, half>::value) {
        Cast(yOutput, normalFloatResult, RoundMode::CAST_NONE, calCount);
    } else {
        Cast(yOutput, normalFloatResult, RoundMode::CAST_RINT, calCount);
    }
    outQue_.EnQue(yOutput);
}

template <typename T, typename OFFSET_T>
__aicore__ inline void RandomStandardNormalV2Op<T, OFFSET_T>::CopyOut()
{
    LocalTensor<T> yOutput = outQue_.DeQue<T>();
    DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(currUbTilingSize_ * sizeof(T));
    DataCopyPad(outputGm_[curOffSet_], yOutput, copyParams);
    outQue_.FreeTensor(yOutput);
}

template <typename T, typename OFFSET_T>
__aicore__ inline uint32_t RandomStandardNormalV2Op<T, OFFSET_T>::ROUND_UP32(const uint32_t x) const
{
    if (x % BLOCK_SIZE != 0) {
        return (x / BLOCK_SIZE + 1) * BLOCK_SIZE;
    }
    return x;
}

} // namespace RandomStandardNormalV2