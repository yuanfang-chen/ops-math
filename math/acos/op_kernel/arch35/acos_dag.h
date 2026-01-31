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
constexpr float FP32_MIN = 2.6184043449710088680149056017399e-19;
// constexpr float FP32_MIN = 2.618404344971009e-19;   // -(__builtin_inff());
// constexpr uint32_t VECTOR_REG_WIDTH = 256;
// constexpr float NEG_MIN_FP16 = -2**(-24)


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

        if constexpr (std::is_same_v<T, float>) {
            __VEC_SCOPE__ {
                for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                    // uint32_t remaining = count - loopIdx * vlSize;
                    // mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(remaining > vlSize ? vlSize : remaining);
                    mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(count);
                    // copyIn
                    MicroAPI::DataCopy(vregInputX, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));
                    // compute
                    computeAcos(vregOutput, vregInputX, mask);
                    // copyOut
                    MicroAPI::DataCopy((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
                }
            }
        } else {
            __VEC_SCOPE__ {
                for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                    // uint32_t remaining = count - loopIdx * vlSize;
                    // mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(remaining > vlSize ? vlSize : remaining);
                    mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(count);
                    // copyIn
                    MicroAPI::DataCopy(vregInputX, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));
                    // x = cast(x, float32)
                    MicroAPI::Cast<float, T, castTraitFp16ToFp32>(vregInputX, vregInputX, mask);
                    // compute
                    computeAcos(vregOutput, vregInputX, mask);
                    // copyOut
                    MicroAPI::Cast<T, float, castTraitFp32ToFp16>(vregOutput, vregOutput, mask);
                    MicroAPI::DataCopy((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
                }
            }
        }
    }

    __aicore__ inline void computeAcos(MicroRegTensorOne &vregOutput,
                                       MicroRegTensorOne &vregInputX, MicroAPI::MaskReg &mask) {
        // 计算 arcsin(x)
        ComputeAsin(vregOutput, vregInputX, mask);
        // 计算 arccos(x)
        MicroRegTensorOne HALF_PI_TENSOR;
        MicroAPI::Duplicate(HALF_PI_TENSOR, HALF_PI, mask);
        // printf("----------------vregOutput[%f]---------------------\n", vregOutput.GetValue(0));
        MicroAPI::Sub(vregOutput, HALF_PI_TENSOR, vregOutput, mask);
    }

    __aicore__ inline void ComputeAsin(MicroRegTensorOne &vregOutput, 
                                       MicroRegTensorOne &vregInputX, MicroAPI::MaskReg &mask) {

        // MicroRegTensorOne sign;
        MicroRegTensorOne sign, absInputX, stepVar1, stepVar2, tmpVar1, tmpVar2, boundaryTenser;
        MicroAPI::RegTensor<int32_t, MicroAPI::RegTraitNumOne> tmpFloor;
        // 获取符号
        getSign(sign, vregInputX, mask);
        // x belongs to (0, 2^(-0.5))，计算该部分的掩码
        MicroAPI::Mul(absInputX, vregInputX, sign, mask);    // 相当于取绝对值
        MicroAPI::Duplicate(boundaryTenser, BOUNDARY, mask);
        MicroAPI::Min(stepVar1, absInputX, boundaryTenser, mask);
        // MicroAPI::Sub(tmpVar2, stepVar1, boundaryTenser, mask);
        MicroAPI::Sub(stepVar1, stepVar1, boundaryTenser, mask);
        MicroAPI::Cast<int32_t, T, castTraitFloor>(tmpFloor, stepVar1, mask);
        MicroAPI::Cast<T, int32_t, castTraitRINT>(stepVar1, tmpFloor, mask);
        MicroAPI::Muls(stepVar1, stepVar1, MINUS_ONE, mask);

        // 按照麦克劳林展开计算定义域为(0, BOUNDARY)部分内容
        MicroAPI::Mul(tmpVar2, absInputX, absInputX, mask); // tmpVar2 = x^2
        computeByTaylor(tmpVar1, absInputX, tmpVar2, mask);
        // 得到定义域为(0, BOUNDARY)的 arcsin(x) 的结果
        MicroAPI::Mul(vregOutput, tmpVar1, stepVar1, mask); // 105

        // x belongs to (2^(-0.5), 1)，计算该部分的掩码
        MicroAPI::Muls(stepVar2, stepVar1, MINUS_ONE, mask);
        MicroAPI::Adds(stepVar2, stepVar2, CONST_ONE, mask);

        // 计算 1-x^2
        // MicroAPI::Adds(absInputX, absInputX, NEG_MIN_FP16, mask);
        MicroAPI::Mul(tmpVar1, absInputX, absInputX, mask);
        MicroAPI::Muls(tmpVar1, tmpVar1, MINUS_ONE, mask);
        MicroAPI::Adds(tmpVar1, tmpVar1, CONST_ONE, mask);
        // sqrt(1-x^2)
        MicroAPI::Sqrt(tmpVar2, tmpVar1, mask);

        computeByTaylor(tmpVar2, tmpVar2/* sqrt(1-x^2) */, tmpVar1/* 1-x^2 */, mask);
        MicroAPI::Muls(tmpVar2, tmpVar2, MINUS_ONE, mask);
        MicroAPI::Adds(tmpVar2, tmpVar2, HALF_PI, mask);
        MicroAPI::Mul(tmpVar2, tmpVar2, stepVar2, mask);

        MicroAPI::Add(vregOutput, vregOutput, tmpVar2, mask);
        MicroAPI::Mul(vregOutput, vregOutput, sign, mask);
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
                                           MicroRegTensorOne &indVar, MicroAPI::MaskReg &mask) {
        // out = taylor8 * indVar(x^2 or 1-x^2)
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
        // MicroAPI::Muls(out, src, Asin_TAYLOR_CONST8, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST7, mask);
        // MicroAPI::Mul(out, out, indVar, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST6, mask);
        // MicroAPI::Mul(out, out, src, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST5, mask);
        // MicroAPI::Mul(out, out, src, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST4, mask);
        // MicroAPI::Mul(out, out, src, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST3, mask);
        // MicroAPI::Mul(out, out, src, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST2, mask);
        // MicroAPI::Mul(out, out, src, mask);

        // MicroAPI::Adds(out, out, Asin_TAYLOR_CONST1, mask);
        // MicroAPI::Mul(out, out, indVar, mask);
        // printf("----------------out[%f]---------------------\n", out.GetValue(0));
    }

    /**
     * Sign
     * 取 src 的符号，输出到 sign 中
     */
    __aicore__ inline void getSign(MicroRegTensorOne &sign, MicroRegTensorOne &src, MicroAPI::MaskReg &mask) {
        // MicroRegTensorOne fpMax, fpMin, tmpVar1, tmpVar2;
        MicroRegTensorOne tmpVar1, tmpVar2;
        // 计算fp32的最大值和最小值
        // MicroAPI::Duplicate(fpMax, FP32_MAX, mask);
        // MicroAPI::Duplicate(fpMin, FP32_MIN, mask);

        MicroAPI::Muls(tmpVar1, src, FP32_MAX, mask);      // tmpVar = x * 2^62
        MicroAPI::Abs(tmpVar2, tmpVar1, mask);          // tmpVar = |x| * 2^62
        MicroAPI::Adds(tmpVar2, tmpVar2, FP32_MIN, mask);  // tmpVar = tmpVar + 2^(-62)
        MicroAPI::Div(sign, tmpVar1, tmpVar2, mask);   // compute sign of src
    }
#endif
};

// template <class U>
template <typename U, typename T = float>
struct AcosDag {
    using OpCopyIn = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    // using OpPreAcosResult = Bind<AcosOp::AcosCustom<U>, OpCopyIn>;
    // using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpPreAcosResult>;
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
