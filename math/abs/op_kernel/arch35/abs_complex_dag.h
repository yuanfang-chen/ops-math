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
#include "simt_api/asc_simt.h"
#include "sim_api/math_functions.h"
#include "kernel_operator.h"

using namespace AscendC;
using namespace Ops::Base;
const int CAST_MODE_NONE = 0;
const int CAST_MODE_RINT = 1;
constexpr uint32_t THREAD_NUM = 1024;

namespace AbsComplexVf {

#ifdef __CCE_AICORE__
template<typename U, typename T = float>
__simt_vf__ __aicore__ launch_bounds__(THREAD_NUM) inline void kernelHypot(__ubuf__ U *x, __ubuf__ T *y, const int64_t totalNum)
{
    for(int64_t i = Simt::GetThreadIdx(); i < totalNum; i += Simt::GetThreadNum()){
        auto realPart = x[i].real;
        auto imagPart = x[i].imag;

        if constexpr (std::is_same_v<T,half>) {
            float real_f = static_cast<float>(realPart);
            float imag_f = static_cast<float>(imagPart);
            float result_f = Simt::hypotf(real_f, imag_f);
            y[i] = static_cast<half>(result_f);
        } else {
            y[i] = Simt::hypotf(realPart, imagPart);
        }
    }
}
#endif

template <class T, class U>
struct AbscomplexCustom : public Vec::ElemwiseUnaryOP<T, U> {
    __aicore__ inline AbscomplexCustom(LocalTensor<T>& dst, LocalTensor<U>& src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        MicroAPI::RegTensor<U, MicroAPI::RegTraitNumTwo> vSrcReg0;
        MicroAPI::RegTensor<T, MicroAPI::RegTraitNumOne> vDstReg0;
        __ubuf__ U* srcAddr = (__ubuf__ U*)(src.GetPhyAddr());
        __ubuf__ T* dstAddr = (__ubuf__ T*)(dst.GetPhyAddr());
        asc_vf_call<AbsComplexVf::KernelHypot<U,T>>(dim3{1024, 1, 1}, dstAddr, srcAddr,count);
#endif
    }
};
} // namespace AbsComplexVf

template <typename U, typename T = float>
struct AbscomplexDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpResult = Bind<AbsComplexVf::AbscomplexCustom<T, U>, OpCopyIn0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif // CANN_CUSTOM_OPS_ABS_COMPLEX_DAG_H