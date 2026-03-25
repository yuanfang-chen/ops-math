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
 * \file asin_dag.h
 * \brief Asin dag - 使用自定义 AsinCustom Vf
 *
 * \note Asin 使用 Taylor 展开近似计算，统一在 float 下计算后 cast 回原类型
 */

#ifndef ASIN_DAG_H
#define ASIN_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "kernel_operator.h"

namespace AsinDag {
using namespace Ops::Base;

constexpr int CastModeToFp32 = 0;
constexpr int CastModeToBf16 = 1;
constexpr int CastModeToFp16 = 2;

// AsinCustom: 自定义 Asin Vf，使用 Taylor 展开近似计算（仅 float 版本）
// asin(x) = arcsin(x)
// 当 x ∈ (-2^(-0.5), 2^(-0.5)) 时: asin(x) = x + 1/6*x^3 + 3/40*x^5 + ...
// 当 x ∈ (-1, -2^(-0.5)) 时: asin(x) = PI/2 - arcsin(sqrt(1-x^2))
// 当 x ∈ (2^(-0.5), 1) 时: asin(x) = arcsin(sqrt(1-x^2)) - PI/2
template <class T>
struct AsinCustom : public Vec::ElemwiseUnaryOP<T, T> {
    __aicore__ inline AsinCustom(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        using MicroAPI = AscendC::MicroAPI;
        using RegTrait = AscendC::MicroAPI::RegTraitNumOne;

        uint32_t dtypeSize = sizeof(T);
        uint32_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
        uint16_t loopNum = CeilDiv(count, VL);
        uint32_t vlSize = VL;

        __VEC_SCOPE__() {
            __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
            __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

            // 注册类型
            MicroAPI::RegTensor<T, RegTrait> vregInput;
            MicroAPI::RegTensor<T, RegTrait> vregTmp1;
            MicroAPI::RegTensor<T, RegTrait> vregTmp2;
            MicroAPI::RegTensor<T, RegTrait> vregRes1;
            MicroAPI::RegTensor<T, RegTrait> vregRes2;
            MicroAPI::RegTensor<T, RegTrait> vregSign;
            MicroAPI::RegTensor<T, RegTrait> vregOutput;

            MicroAPI::MaskReg mask;

            // Taylor 展开系数 (kCOEF)
            constexpr float kCOEF[8] = {
                0.0f,           // kCOEF[0]
                0.166666667f,   // 1/6
                0.075f,         // 3/40
                0.044642859f,   // 5!!/(6!!*7)
                0.030381944f,   // 35/(384)
                0.024350526f,   // 63/(832)
                0.033868949f,   // 231/(448)
                0.041502184f    // 1431/(10912)
            };
            constexpr float NEG_ONE = -1.0f;
            constexpr float HALF_PI = 1.57079632679f;
            constexpr float BOUNDARY = 0.70710678118f;  // 2^(-0.5)

            for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                mask = MicroAPI::UpdateMask<T, RegTrait>(count);

                // Load input
                MicroAPI::DataCopy(vregInput, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));

                // 计算 res2 = PI/2 - asin(sqrt(1 - x^2)) -> vregRes2
                // tmp1 = x^2
                MicroAPI::Mul(vregTmp1, vregInput, vregInput, mask);
                // tmp2 = 1 - x^2
                MicroAPI::Muls(vregTmp2, vregTmp1, NEG_ONE, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, 1.0f, mask);
                // tmp1 = sqrt(1 - x^2)
                MicroAPI::Sqrt(vregTmp1, vregTmp2, mask);

                // Taylor 展开计算 asin(sqrt(1-x^2)) -> vregTmp2
                MicroAPI::Muls(vregTmp2, vregTmp1, 1.0f, mask);
                MicroAPI::Muls(vregTmp2, vregTmp2, kCOEF[7], mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[6], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[5], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[4], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[3], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[2], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[1], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Adds(vregTmp2, vregTmp2, kCOEF[0], mask);
                MicroAPI::Mul(vregTmp2, vregTmp2, vregTmp1, mask);
                MicroAPI::Muls(vregTmp2, vregTmp2, NEG_ONE, mask);
                MicroAPI::Adds(vregRes2, vregTmp2, HALF_PI, mask);

                // 计算 res1 = asin(|x|) Taylor 展开 -> vregRes1
                MicroAPI::Abs(vregTmp1, vregInput, mask);
                MicroAPI::Muls(vregRes1, vregTmp1, 1.0f, mask);
                MicroAPI::Muls(vregRes1, vregRes1, kCOEF[7], mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[6], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[5], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[4], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[3], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[2], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[1], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);
                MicroAPI::Adds(vregRes1, vregRes1, kCOEF[0], mask);
                MicroAPI::Mul(vregRes1, vregRes1, vregTmp1, mask);

                // 计算 sign(x) -> vregSign
                MicroAPI::Abs(vregSign, vregInput, mask);
                MicroAPI::Adds(vregSign, vregSign, 1e-10f, mask);
                MicroAPI::Div(vregSign, vregInput, vregSign, mask);

                // output = sign(x) * res1
                MicroAPI::Mul(vregOutput, vregRes1, vregSign, mask);

                // Store output
                MicroAPI::DataCopy((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
            }
        }
#endif
    }
};

// float 版本：直接计算
template <typename T>
struct AsinOpDirect {
    using InputX = Bind<Vec::CopyIn<T>, Placeholder::In0<T>>;
    using Y = Bind<AsinDag::AsinCustom<T>, InputX>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, Y>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

// half/bfloat16 版本：cast to float -> compute -> cast back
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

}  // namespace AsinDag
#endif  // ASIN_DAG_H
