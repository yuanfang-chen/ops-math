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
 * \file less_dag.h
 * \brief less dag
 */

#ifndef SIGNBIT_FLOAT_DAG_H
#define SIGNBIT_FLOAT_DAG_H


#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace Ops::Base;
using namespace AscendC;

namespace SignbitFloatOp {
constexpr int CAST_NONE_MODE = 0;
const int16_t STATE_BIT_SHF_VALUE = 31;


struct FloatComputeCustom : public Vec::ElemwiseUnaryOP<uint32_t, float32_t> {
    __aicore__ inline FloatComputeCustom(LocalTensor<uint32_t>& dst, LocalTensor<float32_t>& src1, uint32_t count)
    {
#ifdef __CCE_AICORE__
        uint32_t dtypeSize = sizeof(float32_t);
        uint32_t vl = VECTOR_REG_WIDTH / dtypeSize;
        uint16_t loopNum = CeilDivision(count, vl);
        uint32_t vlSize = vl;
        __ubuf__ float32_t* src1Addr = (__ubuf__ float32_t*)src1.GetPhyAddr();
        __ubuf__ uint32_t* dstAddr = (__ubuf__ T*)dst.GetPhyAddr();

        MicroAPI::RegTensor<float32_t, MicroAPI::RegTraitNumOne> vregInput1;
        MicroAPI::RegTensor<uint32_t, MicroAPI::RegTraitNumOne> vregOutput;
        MicroAPI::MaskReg mask;
        __VEC_SCOPE__
        {
            for (uint16_t loopIdx = 0; loopIdx < loopNum; loopIdx++) {
                mask = MicroAPI::UpdateMask<T, MicroAPI::RegTraitNumOne>(count);
                // OpCopyIn
                MicroAPI::DataCopy(vregInput1, (__ubuf__ float32_t*)(src1Addr + loopIdx * vlSize));

                vregInput1=(MicroAPI::RegTensor<uint32_t>)vregInput1

                MicroAPI::ShiftRights<uint32_t,int16_t>(vregOutput, vregInput1, STATE_BIT_SHF_VALUE, mask);
                // OpCopyOut
                MicroAPI::DataCopy((__ubuf__ uint32_t*)(dstAddr + loopIdx * vlSize), vregOutput, mask);
            }
        }
#endif
    }
};

template <typename T>
struct SignbitFloatCompute {
    // 通过Compute构造计算图
    using Input0 = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;

    using OpCastIn0 = Bind<Vec::Cast<float, T, CAST_NONE_MODE>, Input0>;


    using OpFloatCompute = Bind<SignbitFloatOp::FloatComputeCustom<float>, OpCopyIn0, OpCopyIn1Cast>;

    using OpCopyOut = Bind<Vec::CopyOut<uint32_t>, Placeholder::Out0<uint32_t>, OpFloatCompute>;

    // 指定输出节点
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace SignbitFloatOp

#endif // SIGNBIT_FLOAT_DAG_H