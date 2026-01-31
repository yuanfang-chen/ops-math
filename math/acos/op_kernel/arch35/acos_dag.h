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
* \file acos_dag.h
* \brief acos_dag
 */

#ifndef ACOS_DAG_H
#define ACOS_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace AscendC;
using namespace Ops::Base;

constexpr float CONST_ONE = 1.0;
constexpr float MINUS_ONE = -1.0;
constexpr float Asin_TAYLOR_CONST1 = 1.0;
constexpr float Asin_TAYLOR_CONST2 = 0.16666666666666666666666666666667;
constexpr float Asin_TAYLOR_CONST3 = 0.075;
constexpr float Asin_TAYLOR_CONST4 = 0.04464285714285714285714285714286;
constexpr float Asin_TAYLOR_CONST5 = 0.03038194444444444444444444444444;
constexpr float Asin_TAYLOR_CONST6 = 0.02237215909090909090909090909091;
constexpr float Asin_TAYLOR_CONST7 = 0.01735276442307692307692307692308;
constexpr float Asin_TAYLOR_CONST8 = 0.01396484375;
constexpr float FP32_MAX = 4611686018427387904;
constexpr float FP32_MIN = 2.6184043449710088680149056017399e-19;

namespace AcosOp{
const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;

template<class T>
struct AcosCustom : public Vec::ElemwiseBinaryOP<T, T, T> {
#ifdef __CCE_AICORE__
    using MicroRegTensorOne = MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne>;

    constexpr static MicroAPI::CastTrait castTraitFp16ToFp32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                                MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

    constexpr static MicroAPI::CastTrait castTraitFp32ToFp16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                               MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    constexpr static MicroAPI::CastTrait castTraitFloor = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::NO_SAT,
                                                           MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};

    constexpr static MicroAPI::CastTrait castTraitRINT = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                          MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    __aicore__ inline AcosCustom(LocalTensor<T> &dst, LocalTensor<T> &src, uint32_t count) {
        uint32_t dtypeSize = sizeof(T);
        uint32_t vl = VECTOR_REG_WIDTH / dtypeSize;
        uint16_t loopNum = (count + vl - 1) / vl;
        uint32_t vlSize = vl;
        __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        MicroRegTensorOne vregInputX, vregOutput;
        MicroAPI::MaskReg mask;

        // if constexpr (std::is_same_v<T, float>) {
        //     __VEC_SCOPE__ {
        //         for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
        //             mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(count);
        //             MicroAPI::DataCopy(vregInputX, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));
        //             computeAcos(vregOutput, vregInputX, mask);
        //             MicroAPI::DataCopy((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
        //         }
        //     }
        // } else {
        __VEC_SCOPE__ {
            for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(count);
                MicroAPI::DataCopy(vregInputX, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));
                if constexpr (!std::is_same_v<T, float>) {
                    MicroAPI::Cast<float, T, castTraitFp16ToFp32>(vregInputX, vregInputX, mask);
                }
                computeAcos(vregOutput, vregInputX, mask);
                if constexpr (!std::is_same_v<T, float>) {
                    MicroAPI::Cast<T, float, castTraitFp32ToFp16>(vregOutput, vregOutput, mask);
                }
                MicroAPI::DataCopy((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
            }
        }
        // }
    }

    __aicore__ inline void computeAcos(MicroRegTensorOne &vregOutput,
                                       MicroRegTensorOne &vregInputX, MicroAPI::MaskReg &mask) {
        // compute arcsin(x)
        ComputeAsin(vregOutput, vregInputX, mask);
        // compute arccos(x)
        MicroRegTensorOne HALF_PI_TENSOR;
        // HALF_PI: 1.5707963267948966192313216916398;
        MicroAPI::Duplicate(HALF_PI_TENSOR, HALF_PI, mask);
        MicroAPI::Sub(vregOutput, HALF_PI_TENSOR, vregOutput, mask);
    }

    __aicore__ inline void ComputeAsin(MicroRegTensorOne &vregOutput, 
                                       MicroRegTensorOne &vregInputX, MicroAPI::MaskReg &mask) {
        MicroRegTensorOne sign, absInputX, stepVar1, stepVar2, tmpVar1, tmpVar2, boundaryTenser, vregOutput2;
        MicroAPI::RegTensor<int32_t, MicroAPI::RegTraitNumOne> tmpFloor;
        // get sign
        getSign(sign, vregInputX, mask);
        // x belongs to (0, 2^(-0.5))
        MicroAPI::Mul(absInputX, vregInputX, sign, mask);
        // BOUNDARY 2^(-0.5): 0.70710678118654752440084436210485;
        MicroAPI::Duplicate(boundaryTenser, BOUNDARY, mask);
        MicroAPI::Min(stepVar1, absInputX, boundaryTenser, mask);
        MicroAPI::Sub(stepVar1, stepVar1, boundaryTenser, mask);
        MicroAPI::Cast<int32_t, T, castTraitFloor>(tmpFloor, stepVar1, mask);
        MicroAPI::Cast<T, int32_t, castTraitRINT>(stepVar1, tmpFloor, mask);
        MicroAPI::Muls(stepVar1, stepVar1, MINUS_ONE, mask);

        // compute and get (0, 2^(-0.5)) arcsin(x) result
        MicroAPI::Mul(tmpVar2, absInputX, absInputX, mask);
        computeByTaylor(tmpVar1, absInputX, tmpVar2, mask);
        MicroAPI::Mul(vregOutput, tmpVar1, stepVar1, mask);

        // x belongs to (2^(-0.5), 1)
        MicroAPI::Muls(stepVar2, stepVar1, MINUS_ONE, mask);
        MicroAPI::Adds(stepVar2, stepVar2, CONST_ONE, mask);

        // compute 1-x^2 and sqrt(1-x^2)
        MicroAPI::Mul(tmpVar1, absInputX, absInputX, mask);
        MicroAPI::Muls(tmpVar1, tmpVar1, MINUS_ONE, mask);
        MicroAPI::Adds(tmpVar1, tmpVar1, CONST_ONE, mask);
        MicroAPI::Sqrt(tmpVar2, tmpVar1, mask);

        // compute and get (2^(-0.5), 1) arcsin(x) result
        computeByTaylor(vregOutput2, tmpVar2, tmpVar1, mask);
        MicroAPI::Muls(vregOutput2, vregOutput2, MINUS_ONE, mask);
        MicroAPI::Adds(vregOutput2, vregOutput2, HALF_PI, mask);
        MicroAPI::Mul(vregOutput2, vregOutput2, stepVar2, mask);

        MicroAPI::Add(vregOutput, vregOutput, vregOutput2, mask);
        MicroAPI::Mul(vregOutput, vregOutput, sign, mask);
    }

    /**
     * computeByTaylor
     *
     * @param out 输出结果
     * @param src 源数据
     * @param indVar 自变量 若src为 x, 则 indVar 为 x^2;
     *                     若src为 sqrt(1 - src^2), 则 indVar 为 1-x^2
     */
    __aicore__ inline void computeByTaylor(MicroRegTensorOne &out, MicroRegTensorOne &src,
                                           MicroRegTensorOne &indVar, MicroAPI::MaskReg &mask) {
        MicroAPI::Muls(out, indVar, Asin_TAYLOR_CONST8, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST7, mask);
        MicroAPI::Mul(out, out, indVar, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST6, mask);
        MicroAPI::Mul(out, out, indVar, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST5, mask);
        MicroAPI::Mul(out, out, indVar, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST4, mask);
        MicroAPI::Mul(out, out, indVar, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST3, mask);
        MicroAPI::Mul(out, out, indVar, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST2, mask);
        MicroAPI::Mul(out, out, indVar, mask);

        MicroAPI::Adds(out, out, Asin_TAYLOR_CONST1, mask);
        MicroAPI::Mul(out, out, src, mask);
    }

    __aicore__ inline void getSign(MicroRegTensorOne &sign, MicroRegTensorOne &src, MicroAPI::MaskReg &mask) {
        MicroRegTensorOne tmpVar1, tmpVar2;

        MicroAPI::Muls(tmpVar1, src, FP32_MAX, mask);
        MicroAPI::Abs(tmpVar2, tmpVar1, mask);
        MicroAPI::Adds(tmpVar2, tmpVar2, FP32_MIN, mask);
        MicroAPI::Div(sign, tmpVar1, tmpVar2, mask);
    }
#endif
};

// template <class U>
template <typename U, typename T = float>
struct AcosDag {
    using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInCast = Bind<Vec::Cast<T, U, CAST_MODE_NONE>, OpCopyIn>;
    using OpPreAcosResult = Bind<AcosOp::AcosCustom<T>, OpCopyInCast>;
    using OpResultCast = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpPreAcosResult>;
    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResultCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
}
#endif //ACOS_DAG_H
