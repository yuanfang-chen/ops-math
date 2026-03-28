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
 * \file asin_dag.h
 * \brief Asin dag - 严格参考 asc-devkit asin_c310_impl.h 实现
 */

#ifndef ASIN_DAG_H
#define ASIN_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

namespace AsinDag {
using namespace Ops::Base;
using namespace AscendC;

constexpr int CastModeToFp32 = 0;
constexpr int CastModeToBf16 = 1;
constexpr int CastModeToFp16 = 2;

constexpr float NUM_ONE = 1.0f;
constexpr float NEG_ONE = -1.0f;
constexpr float HALF_PI = 1.5707963267948966192313216916398f;
constexpr float BOUNDARY = 0.70710678118654752440084436210485f;

constexpr float kCOEF[8] = {
    1.0f,
    0.16666666666666666666666666666667f,
    0.075f,
    0.04464285714285714285714285714286f,
    0.03038194444444444444444444444444f,
    0.02237215909090909090909090909091f,
    0.01735276442307692307692307692308f,
    0.01396484375f,
};

#ifdef __CCE_AICORE__
constexpr static MicroAPI::CastTrait kAsinCastTraitNone = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING,
    MicroAPI::RoundMode::CAST_NONE};
constexpr static MicroAPI::CastTrait kAsinCastTraitFloor = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING,
    MicroAPI::RoundMode::CAST_FLOOR};
constexpr static MicroAPI::CastTrait kAsinCastTraitRint = {
    MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT, MicroAPI::MaskMergeMode::ZEROING,
    MicroAPI::RoundMode::CAST_RINT};
#endif

template <class T>
__aicore__ inline void AsinTaylorComputeInner(
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& dstReg, MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& srcReg,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::Muls(dstReg, dstReg, kCOEF[7], mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[6], mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[5], mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[4], mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[3], mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[2], mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[1], mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
    MicroAPI::Adds(dstReg, dstReg, kCOEF[0], mask);
}

template <class T>
__aicore__ inline void AsinTaylorCompute(
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& dstReg, MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& srcReg,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> tmpReg;
    MicroAPI::Mul(dstReg, srcReg, srcReg, mask);
    MicroAPI::Mul(tmpReg, srcReg, srcReg, mask);
    AsinTaylorComputeInner<T>(dstReg, tmpReg, mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
}

template <class T>
__aicore__ inline void AsinTaylorComputeBySquareValue(
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& dstReg, MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& srcReg,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::Muls(dstReg, srcReg, NUM_ONE, mask);
    AsinTaylorComputeInner<T>(dstReg, srcReg, mask);
    MicroAPI::Sqrt(srcReg, srcReg, mask);
    MicroAPI::Mul(dstReg, dstReg, srcReg, mask);
}

template <class T>
__aicore__ inline void CalRes2(
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& resReg, MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& srcReg,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> tmpReg;
    MicroAPI::Mul(tmpReg, srcReg, srcReg, mask);
    MicroAPI::Muls(tmpReg, tmpReg, NEG_ONE, mask);
    MicroAPI::Adds(tmpReg, tmpReg, NUM_ONE, mask);
    MicroAPI::Sqrt(tmpReg, tmpReg, mask);
    AsinTaylorCompute<T>(resReg, tmpReg, mask);
    MicroAPI::Muls(resReg, resReg, NEG_ONE, mask);
    MicroAPI::Adds(resReg, resReg, HALF_PI, mask);
}

template <class T>
__aicore__ inline void ProcessBranch(
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& resReg1,
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& resReg2, MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& tmpReg,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::RegTensor<int32_t, MicroAPI::RegTraitNumOne> s32Reg;
    MicroAPI::Mins(tmpReg, tmpReg, BOUNDARY, mask);
    MicroAPI::Adds(tmpReg, tmpReg, -BOUNDARY, mask);
    MicroAPI::Cast<int32_t, T, kAsinCastTraitFloor>(s32Reg, tmpReg, mask);
    MicroAPI::Cast<T, int32_t, kAsinCastTraitRint>(tmpReg, s32Reg, mask);
    MicroAPI::Muls(tmpReg, tmpReg, NEG_ONE, mask);
    MicroAPI::Mul(resReg1, resReg1, tmpReg, mask);
    MicroAPI::Muls(tmpReg, tmpReg, NEG_ONE, mask);
    MicroAPI::Adds(tmpReg, tmpReg, NUM_ONE, mask);
    MicroAPI::Mul(resReg2, resReg2, tmpReg, mask);
    MicroAPI::Add(resReg1, resReg1, resReg2, mask);
}

template <class T>
__aicore__ inline void GetSign(
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& dstReg, MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>& srcReg,
    MicroAPI::MaskReg& mask)
{
    MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> denominatorReg;
    constexpr float FP16_MAX = 32768.0f;
    constexpr float FP16_MIN = 3.0517578125e-05f;
    constexpr float FP32_MAX = 4611686018427387904.0f;
    constexpr float FP32_MIN = 2.168404344971009e-19f;
    constexpr float kFpMax = sizeof(T) == sizeof(float) ? FP32_MAX : FP16_MAX;
    constexpr float kFpMin = sizeof(T) == sizeof(float) ? FP32_MIN : FP16_MIN;
    MicroAPI::Muls(dstReg, srcReg, kFpMax, mask);
    MicroAPI::Abs(denominatorReg, dstReg, mask);
    MicroAPI::Adds(denominatorReg, denominatorReg, kFpMin, mask);
    MicroAPI::Div(dstReg, dstReg, denominatorReg, mask);
}

template <class T>
struct AsinCustom : public Vec::ElemwiseUnaryOP<T, T> {
    __aicore__ inline AsinCustom(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(T);
        uint16_t loopNum = CeilDivision(count, VL);
        uint32_t stride = VL;

        __VEC_SCOPE__
        {
            __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
            __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> srcReg;
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> dstReg;
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> resReg1;
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> resReg2;
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> signReg;
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> tmpReg;
            MicroAPI::MaskReg mask;

            for (uint16_t i = 0; i < loopNum; ++i) {
                mask = MicroAPI::UpdateMask<T>(count);
                MicroAPI::LoadAlign(srcReg, srcAddr + i * stride);

                CalRes2<T>(resReg2, srcReg, mask);

                MicroAPI::Mul(tmpReg, srcReg, srcReg, mask);
                AsinTaylorComputeBySquareValue<T>(resReg1, tmpReg, mask);

                ProcessBranch<T>(resReg1, resReg2, tmpReg, mask);
                GetSign<T>(signReg, srcReg, mask);
                MicroAPI::Mul(dstReg, resReg1, signReg, mask);

                MicroAPI::StoreAlign(dstAddr + i * stride, dstReg, mask);
            }
        }
#endif
    }
};

template <typename T>
struct AsinOpDirect {
    using InputX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using Y = Bind<AsinDag::AsinCustom<T>, InputX>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Y>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

template <typename T>
struct AsinOpWithCast {
    using OpCopyIn = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using Cast0 = Bind<Vec::Cast<float, T, CastModeToFp32>, OpCopyIn>;
    using OpAsin = Bind<AsinDag::AsinCustom<float>, Cast0>;
    using Cast1 = Bind<Vec::Cast<T, float, CastModeToFp16>, OpAsin>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Cast1>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

} // namespace AsinDag
#endif // ASIN_DAG_H