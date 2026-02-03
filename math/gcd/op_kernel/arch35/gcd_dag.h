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
 * \file gcd_dag.h
 * \brief gcd dag
 */

#ifndef GCD_DAG_H
#define GCD_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

using namespace Ops::Base;
using namespace AscendC;

namespace GcdOp {
#ifdef __CCE_AICORE__
template <typename T>
__simt_vf__ __aicore__
    LAUNCH_BOUND(1024) inline void GcdVec(__ubuf__ T* dst, __ubuf__ T* src1, __ubuf__ T* src2, int count)
{
    for (uint32_t index = static_cast<uint32_t>(Simt::GetThreadIdx()); index < count;
         index += static_cast<uint32_t>(Simt::GetThreadNum())) {
        T a = abs(src1[index]);
        T b = abs(src2[index]);
        if (a == 0) {
            dst[index] = b;
            continue;
        }
        if (b == 0) {
            dst[index] = a;
            continue;
        }

        T shift = __builtin_ffs(a | b) - 1;
        a >>= __builtin_ffs(a) - 1;
        b >>= __builtin_ffs(b) - 1;
        while (b != 0) {
            b >>= __builtin_ffs(b) - 1;
            if (a > b) {
                T temp = a;
                a = b;
                b = temp;
            }
            b = b - a;
        }
        dst[index] = a << shift;
    }
}
#endif

template <class T>
struct GcdNode : public Vec::ElemwiseBinaryOP<T, T, T> {
    __aicore__ inline GcdNode(LocalTensor<T>& dst, LocalTensor<T>& src1, LocalTensor<T>& src2, int count)
    {
#ifdef __CCE_AICORE__
        __ubuf__ T* dst_1 = (__ubuf__ T*)dst.GetPhyAddr();
        __ubuf__ T* src1_1 = (__ubuf__ T*)src1.GetPhyAddr();
        __ubuf__ T* src2_1 = (__ubuf__ T*)src2.GetPhyAddr();
        AscendC::Simt::VF_CALL<GcdVec<T>>(AscendC::Simt::Dim3{1024}, dst_1, src1_1, src2_1, count);
#endif
    }
};


template <typename T>
struct GcdCompute {
    using InputX1 = Bind<Vec::CopyInBrc<T>, Placeholder::In0<T>>;
    using InputX2 = Bind<Vec::CopyInBrc<T>, Placeholder::In1<T>>;
    using GcdRes = Bind<GcdNode<T>, InputX1, InputX2>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, GcdRes>;
    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace GcdOp

#endif // GCD_DAG_H