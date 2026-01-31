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
* \file acos_dag.cpp
* \brief acos_dag
 */

#ifndef ACOS_DAG_H
#define ACOS_DAG_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

/*
 * 由诱导公式知：sin(x) = cos(PI / 2 - x)，因此：arcsin(x)  = PI / 2 - arccos(x)
 * 由此 arccos(x) = PI / 2 - arcsin(x) = PI / 2 - (x + 1/6*x^3 + 3/40*x^5 + 5/112*x^7 + ... + 13!!/(14!!*15)*x^15)
 *
 * arccos(x)的定义域为[-1, 1]，若用麦克劳林展开，当数值趋于1或者-1时候，收敛速度呈指数级增长
 * 实现思路为区间归约+麦克劳林展开，将定义域规约在[0, 2^(-0.5)]，并用麦克劳林展开计算
 */
using namespace AscendC;
using namespace Ops::Base;

constexpr float CONST_ONE = 1.0;
constexpr float MINUS_ONE = -1.0;
// constexpr float HALF_PI = 1.5707963267948966192313216916398;
// 归约上界：2^(-0.5)
// constexpr float BOUNDARY = 0.70710678118654752440084436210485;

// 麦克劳林展开系数
constexpr float Asin_TAYLOR_CONST1 = 1.0;
constexpr float Asin_TAYLOR_CONST2 = 0.16666666666666666666666666666667;
constexpr float Asin_TAYLOR_CONST3 = 0.075;
constexpr float Asin_TAYLOR_CONST4 = 0.04464285714285714285714285714286;
constexpr float Asin_TAYLOR_CONST5 = 0.03038194444444444444444444444444;
constexpr float Asin_TAYLOR_CONST6 = 0.02237215909090909090909090909091;
constexpr float Asin_TAYLOR_CONST7 = 0.01735276442307692307692307692308;
constexpr float Asin_TAYLOR_CONST8 = 0.01396484375;
constexpr float FP32_MAX = 4611686018427387904;     // __builtin_inff();
constexpr float FP32_MIN = 2.618404344971009e-19;   // -(__builtin_inff());
// constexpr uint32_t VECTOR_REG_WIDTH = 256;


namespace AcosOp{
const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;

template<class T>
struct PreAcos : public Vec::ElemwiseBinaryOP<T, T, T> {
    using MicroRegTensorOne = AscendC::MicroAPI::RegTensor<T, AscendC::MicroAPI::RegTraitNumOne>;

    constexpr static AscendC::MicroAPI::CastTrait castTraitFp16ToFp32 = {AscendC::MicroAPI::RegLayout::ZERO,
                                                                         AscendC::MicroAPI::SatMode::UNKNOWN,
                                                                         AscendC::MicroAPI::MaskMergeMode::ZEROING,
                                                                         RoundMode::UNKNOWN};

    constexpr static AscendC::MicroAPI::CastTrait castTraitFp32ToFp16 = {AscendC::MicroAPI::RegLayout::ZERO,
                                                                         AscendC::MicroAPI::SatMode::NO_SAT,
                                                                         AscendC::MicroAPI::MaskMergeMode::ZEROING,
                                                                         RoundMode::CAST_RINT};

    constexpr static AscendC::MicroAPI::CastTrait castTraitFloor = {AscendC::MicroAPI::RegLayout::UNKNOWN,
                                                                    AscendC::MicroAPI::SatMode::NO_SAT,
                                                                    AscendC::MicroAPI::MaskMergeMode::ZEROING,
                                                                    RoundMode::CAST_FLOOR};

    constexpr static AscendC::MicroAPI::CastTrait castTraitRINT = {AscendC::MicroAPI::RegLayout::ZERO,
                                                                   AscendC::MicroAPI::SatMode::NO_SAT,
                                                                   AscendC::MicroAPI::MaskMergeMode::ZEROING,
                                                                   RoundMode::CAST_RINT};

    __aicore__ inline PreAcos(LocalTensor<T> &dst, LocalTensor<T> &src, uint32_t count) {
#ifdef __CCE_AICORE__
        uint32_t dtypeSize = sizeof(T);
        uint32_t vl = VECTOR_REG_WIDTH / dtypeSize;
        uint16_t loopNum = (count + vl - 1) / vl;
        uint32_t vlSize = vl;
        __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        MicroRegTensorOne vregInputX, vregOutput;
        AscendC::MicroAPI::MaskReg mask;

        __VEC_SCOPE__ {
            for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                uint32_t remaining = count - loopIdx * vlSize;
                mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(remaining > vlSize ? vlSize : remaining);
                // mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(count);
                // copyIn
                MicroAPI::DataCopy(vregInputX, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));
                // x = cast(x, float32)
                // if constexpr (!IsSameType<float, T>::value) {
                //     MicroAPI::Cast<float, T, castTraitFp16ToFp32>(vregInputX, vregInputX, mask);
                // }
                // compute
                computeAcos(vregOutput, vregInputX, mask);
                // copyOut
                // if constexpr (!IsSameType<float, T>::value) {
                //     MicroAPI::Cast<T, float, castTraitFp32ToFp16>(vregOutput, vregOutput, mask);
                // }
                MicroAPI::DataCopy((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
            }
        }
    }

    __aicore__ inline void computeAcos(MicroRegTensorOne &vregOutput,
                                       MicroRegTensorOne &vregInputX, AscendC::MicroAPI::MaskReg &mask) {
        // 计算 arcsin(x)
        ComputeAsin(vregOutput, vregInputX, mask);
        // 计算 arccos(x)
        MicroRegTensorOne HALF_PI_TENSOR;
        AscendC::MicroAPI::Duplicate(HALF_PI_TENSOR, HALF_PI, mask);
        AscendC::MicroAPI::Sub(vregOutput, HALF_PI_TENSOR, vregOutput, mask);
    }

    __aicore__ inline void ComputeAsin(MicroRegTensorOne &vregOutput, 
                                       MicroRegTensorOne &vregInputX, AscendC::MicroAPI::MaskReg &mask) {

        MicroRegTensorOne sign;
        MicroRegTensorOne absInputX, stepVar1, stepVar2, tmpVar1, tmpVar2, boundaryTenser;
        // 获取符号
        getSign(sign, vregInputX, mask);
        // 阶段一：预处理数据
        AscendC::MicroAPI::Muls(absInputX, vregInputX, sign, mask);    // 相当于取绝对值
        AscendC::MicroAPI::Duplicate(boundaryTenser, BOUNDARY, mask);
        AscendC::MicroAPI::Mins(stepVar1, absInputX, boundaryTenser, mask);
        // AscendC::MicroAPI::Sub(tmpVar1, stepVar1, boundaryTenser, mask);
        AscendC::MicroAPI::Sub(stepVar1, stepVar1, boundaryTenser, mask);
        // AscendC::MicroAPI::Cast<int, T, castTraitFloor>(tmpVar1, stepVar1, mask);
        // AscendC::MicroAPI::Cast<T, int, castTraitRINT>(tmpVar2, tmpVar1, mask);
        AscendC::MicroAPI::Muls(stepVar1, tmpVar2, MINUS_ONE, mask);

        // 阶段二：输入参数，按照麦克劳林展开计算
        AscendC::MicroAPI::Mul(tmpVar2, absInputX, absInputX, mask); // tmpVar2 = x^2
        computeByTaylor(tmpVar1, absInputX, tmpVar2, mask);
        // 得到部分 arcsin(x) 的结果
        AscendC::MicroAPI::Mul(vregOutput, tmpVar1, stepVar1, mask); // 105
        AscendC::MicroAPI::Muls(stepVar1, stepVar1, MINUS_ONE, mask);
        AscendC::MicroAPI::Adds(stepVar1, stepVar1, CONST_ONE, mask);

        // 计算 1-x^2
        AscendC::MicroAPI::Mul(tmpVar1, absInputX, absInputX, mask);
        AscendC::MicroAPI::Muls(tmpVar1, tmpVar1, MINUS_ONE, mask);
        AscendC::MicroAPI::Adds(tmpVar1, tmpVar1, CONST_ONE, mask);
        // sqrt(1-x^2)
        AscendC::MicroAPI::Sqrt(tmpVar2, tmpVar1, mask);
        computeByTaylor(stepVar2, tmpVar1 /* 1-x^2 */, tmpVar2 /* sqrt(1-x^2) */, mask);

        AscendC::MicroAPI::Muls(stepVar2, stepVar2, MINUS_ONE, mask);
        AscendC::MicroAPI::Adds(stepVar2, stepVar2, HALF_PI, mask);
        AscendC::MicroAPI::Mul(stepVar2, stepVar2, stepVar1, mask);
        AscendC::MicroAPI::Add(stepVar2, stepVar2, vregOutput, mask);
        AscendC::MicroAPI::Mul(vregOutput, stepVar2, sign, mask);
    }

    /**
     * computeByTaylor
     *
     * @param out 输出结果
     * @param src 源数据
     * @param indVar 自变量 若src为 x, 则 indVar 为 x^2;
     *                     若src为 1-x^2, 则 indVar 为 sqrt(1 - src^2)
     */
    __aicore__ inline void computeByTaylor(MicroRegTensorOne &out, MicroRegTensorOne &src,
                                           MicroRegTensorOne &indVar, AscendC::MicroAPI::MaskReg &mask) {
        // out = taylor8 * indVar(x^2 or 1-x^2)
        AscendC::MicroAPI::Muls(out, src, Asin_TAYLOR_CONST8, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST7, mask);
        AscendC::MicroAPI::Mul(out, out, indVar, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST6, mask);
        AscendC::MicroAPI::Mul(out, out, src, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST5, mask);
        AscendC::MicroAPI::Mul(out, out, src, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST4, mask);
        AscendC::MicroAPI::Mul(out, out, src, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST3, mask);
        AscendC::MicroAPI::Mul(out, out, src, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST2, mask);
        AscendC::MicroAPI::Mul(out, out, src, mask);

        AscendC::MicroAPI::Adds(out, out, Asin_TAYLOR_CONST1, mask);
        AscendC::MicroAPI::Mul(out, out, indVar, mask);
    }

    /**
     * Sign
     * 取 src 的符号，输出到 sign 中
     */
    __aicore__ inline void getSign(MicroRegTensorOne &sign, MicroRegTensorOne &src, AscendC::MicroAPI::MaskReg &mask) {
        MicroRegTensorOne fpMax, fpMin, tmpVar1, tmpVar2;
        // 计算fp32的最大值合最小值
        AscendC::MicroAPI::Duplicate(fpMax, FP32_MAX, mask);
        AscendC::MicroAPI::Duplicate(fpMin, FP32_MIN, mask);

        AscendC::MicroAPI::Mul(tmpVar1, src, fpMax, mask);      // tmpVar = x * 2^62
        AscendC::MicroAPI::Abs(tmpVar2, tmpVar1, mask);          // tmpVar = |x| * 2^62
        AscendC::MicroAPI::Add(tmpVar2, tmpVar2, fpMin, mask);  // tmpVar = tmpVar + 2^(-62)
        AscendC::MicroAPI::Div(sign, tmpVar1, tmpVar2, mask);   // compute sign of src
    }
#endif
};

// template <class U>
template <typename U, typename T = float>
struct AcosDag {
    using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    // using OpPreAcosResult = Bind<AcosOp::PreAcos<U>, OpCopyIn>;
    // using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpPreAcosResult>;
    using OpCopyInCast = Bind<Vec::Cast<T, U, CAST_MODE_NONE>, OpCopyIn>;
    using OpPreAcosResult = Bind<AcosOp::PreAcos<T>, OpCopyInCast>;
    using OpResultCast = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpPreAcosResult>;
    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResultCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
}
#endif //ACOS_DAG_H
