/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file abs_dag_complex.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_ABS_DAG_COMPLEX_H
#define CANN_CUSTOM_OPS_ABS_DAG_COMPLEX_H
#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/util/elems.h"

using namespace AscendC;
using namespace Ops::Base;

namespace AbscomplexDag1 {

template<class T, class U>
struct AbscomplexCustom : public Vec::ElemwiseUnaryOP<T, U> {
    __aicore__ inline AbscomplexCustom(LocalTensor<T> &dst, LocalTensor<U> &src, uint32_t count) {
#ifdef __CCE_AICORE__
        uint32_t elemSize = sizeof(U);
        uint32_t baseTypeSize = elemSize / 2;
        uint32_t vl = VECTOR_REG_WIDTH / (8 * baseTypeSize); // 每批处理元素数（complex64=8，complex32=16）
        uint32_t remainNum = count % vl;        // 剩余元素数（补全未定义变量）
        uint16_t loopNum = CeilDivision(count, vl);
        uint32_t vlSize = vl;

        __ubuf__ U* srcAddr = (__ubuf__ U*)src.GetPhyAddr();
        __ubuf__ T* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        if constexpr (std::is_same_v<U, complex64> && std::is_same_v<T, float>) {
            MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregReal;
            MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregImag;
            MicroAPI::RegTensor<float, MicroAPI::RegTraitNumOne> vregOutput;

            __VEC_SCOPE__ {
                for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                    uint32_t curVl = (loopIdx == loopNum - 1 && remainNum != 0) ? remainNum : vl;
                    mask = MicroAPI::UpdateMask<float, MicroAPI::RegTraitNumOne>(curVl); //计算当前批次有效元素数

                    __ubuf__ float* realPtr = &(((float*)srcAddr)[loopIdx * vl * 2]);
                    __ubuf__ float* imagPtr = &(((float*)srcAddr)[loopIdx * vl * 2 + 1]);

                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(vregReal, realPtr, mask);
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_NORM>(vregImag, imagPtr, mask);

                    MicroAPI::Mul(vregReal, vregReal, vregReal, mask);
                    MicroAPI::Mul(vregImag, vregImag, vregImag, mask);
                    MicroAPI::Add(vregReal, vregImag, vregOutput, mask);
                    MicroAPI::Sqrt(vregOutput, vregOutput, mask);       

                    MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_NORM_B32>(
                        dstAddr + loopIdx * vl, vregOutput, mask);
                }
            }
        }
        else if constexpr (std::is_same_v<U, complex32> && std::is_same_v<T, half>) {
            MicroAPI::RegTensor<half, MicroAPI::RegTraitNumOne> vregReal;
            MicroAPI::RegTensor<half, MicroAPI::RegTraitNumOne> vregImag;
            MicroAPI::RegTensor<half, MicroAPI::RegTraitNumOne> vregOutput;
            uint16_t mask = 0;

            __VEC_SCOPE__ {
                for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                    uint32_t curVl = (loopIdx == loopNum - 1 && remainNum != 0) ? remainNum : vl;
                    mask = MicroAPI::UpdateMask<half, MicroAPI::RegTraitNumOne>(curVl);

                    __ubuf__ half* realPtr = &(((half*)srcAddr)[loopIdx * vl * 2]);
                    __ubuf__ half* imagPtr = &(((half*)srcAddr)[loopIdx * vl * 2 + 1]);

                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_NORM>(vregReal, realPtr, mask);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_NORM>(vregImag, imagPtr, mask);

                    MicroAPI::Mul(vregReal, vregReal, vregReal, mask);
                    MicroAPI::Mul(vregImag, vregImag, vregImag, mask);
                    MicroAPI::Add(vregReal, vregImag, vregOutput, mask);
                    MicroAPI::Sqrt(vregOutput, vregOutput, mask);

                    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_NORM_B32>(
                        dstAddr + loopIdx * vl, vregOutput, mask);
                }
            }
        }
        }
#endif
    }
}; //AbscomplexDag1

template <typename U, typename T = float>
struct AbscomplexDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpResult = Bind<AbscomplexDag1::AbscomplexCustom<T, U>, OpCopyIn0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_ABS_COMPLEX_DAG_H