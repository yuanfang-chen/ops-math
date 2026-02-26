/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file hard_swish_dag.h
 * \brief HardSwish DAG definition for arch35
 * Formula: y = x * ReLU6(x + 3) / 6
 */

#ifndef CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
#define CANN_CUSTOM_OPS_HARD_SWISH_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/util/elems.h"

using namespace Ops::Base;
using namespace AscendC;

const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;

const float FP32_SIX = 6.0f;
const float FP32_THREE = 3.0f;
const float FP32_ZERO = 0.0f;
const float FP32_ONE_SIXTH = 0.16666667f;

#ifdef __CCE_AICORE__
constexpr static AscendC::MicroAPI::CastTrait castTrait0 = { AscendC::MicroAPI::RegLayout::ZERO,
AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN };
constexpr static AscendC::MicroAPI::CastTrait castTrait1 = { AscendC::MicroAPI::RegLayout::ZERO,
AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT };
#endif

namespace HardSwishDagNs {

template<class T>
struct HardSwishCustom : public Vec::ElemwiseUnaryOP<T, T> {
    __aicore__ inline HardSwishCustom(LocalTensor<T> &dst, LocalTensor<T> &src, uint32_t count) {
#ifdef __CCE_AICORE__
        uint32_t dtypeSize = sizeof(float);
        uint32_t vl = VECTOR_REG_WIDTH / dtypeSize;
        uint16_t loopNum = CeilDivision(count, vl);
        uint32_t vlSize = vl;
        __ubuf__ T* srcAddr = (__ubuf__ T*)src.GetPhyAddr();
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregInput;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregAdd3;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregReLU6;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregMul;
        MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregOutput;
        MicroAPI::MaskReg mask;

        if constexpr(std::is_same_v<T, float>) {
            __VEC_SCOPE__ {
                for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                    mask = MicroAPI::UpdateMask<float, MicroAPI::RegTraitNumOne>(count);
                    MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_NORM>(vregInput, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));

                    MicroAPI::Duplicate(vregAdd3, FP32_THREE);
                    MicroAPI::Add(vregAdd3, vregInput, vregAdd3, mask);
                    MicroAPI::Maxs(vregReLU6, vregAdd3, FP32_ZERO, mask);
                    MicroAPI::Mins(vregReLU6, vregReLU6, FP32_SIX, mask);
                    MicroAPI::Mul(vregMul, vregInput, vregReLU6, mask);
                    MicroAPI::Muls(vregOutput, vregMul, FP32_ONE_SIXTH, mask);

                    MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_NORM_B32>((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
                }
            }
        } else {
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregInput16;
            MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vregOutput16;
            __VEC_SCOPE__ {
                for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                    mask = MicroAPI::UpdateMask<float, MicroAPI::RegTraitNumOne>(count);
                    MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(vregInput16, (__ubuf__ T*)(srcAddr + loopIdx * vlSize));
                    MicroAPI::Cast<float, T, castTrait0>(vregInput, vregInput16, mask);

                    MicroAPI::Duplicate(vregAdd3, FP32_THREE);
                    MicroAPI::Add(vregAdd3, vregInput, vregAdd3, mask);
                    MicroAPI::Maxs(vregReLU6, vregAdd3, FP32_ZERO, mask);
                    MicroAPI::Mins(vregReLU6, vregReLU6, FP32_SIX, mask);
                    MicroAPI::Mul(vregMul, vregInput, vregReLU6, mask);
                    MicroAPI::Muls(vregOutput, vregMul, FP32_ONE_SIXTH, mask);

                    MicroAPI::Cast<T, float, castTrait1>(vregOutput16, vregOutput, mask);
                    MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>((__ubuf__ T*)(dstAddr + loopIdx * vlSize), vregOutput16, mask);
                }
            }
        }
#endif
    }
};
} // namespace HardSwishDagNs

template <typename U, typename T = float>
struct HardSwishDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;

    using OpCopyIn0Cast = Bind<Vec::Cast<T, U, CAST_MODE_NONE>, OpCopyIn0>;
    using OpResult1 = Bind<HardSwishDagNs::HardSwishCustom<T>, OpCopyIn0Cast>;
    using OpResultCast = Bind<Vec::Cast<U, T, CAST_MODE_RINT>, OpResult1>;

    using OpCopyOut = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpResultCast>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif  // CANN_CUSTOM_OPS_HARD_SWISH_DAG_H
