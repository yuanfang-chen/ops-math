/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * ......
 */

#ifndef CANN_CUSTOM_OPS_ABS_DAG_COMPLEX_H
#define CANN_CUSTOM_OPS_ABS_DAG_COMPLEX_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"
#include "atvoss/util/elems.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"


using namespace AscendC;
using namespace Ops::Base;

namespace AbsComplexVf {

constexpr uint32_t THREAD_NUM = 1024;

// 将 KernelHypot 的定义移到使用它的结构体之前
template <typename U, typename T = float>
__simt_vf__ __launch_bounds__(1024) inline void KernelHypot(__ubuf__ U *x, __ubuf__ T *y, const int64_t totalNum)
{
    for (int64_t i = Simt::GetThreadIdx(); i < totalNum; i += Simt::GetThreadNum()) {
        auto realPart = x[i].real;
        auto imagPart = x[i].imag;

        if constexpr (std::is_same_v<T, half>) {
            float real_f = static_cast<float>(realPart);
            float imag_f = static_cast<float>(imagPart);
            float result_f = hypotf(real_f, imag_f);
            y[i] = static_cast<half>(result_f);
        } else {
            y[i] = hypotf(realPart, imagPart);
        }
    }
}

template <class T, class U>
struct AbscomplexCustom : public Vec::ElemwiseUnaryOP<T, U> {
    __aicore__ inline AbscomplexCustom(LocalTensor<T> &dst, LocalTensor<U> &src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        __ubuf__ U *srcAddr = (__ubuf__ U *)(src.GetPhyAddr());
        __ubuf__ T *dstAddr = (__ubuf__ T *)(dst.GetPhyAddr());
        // 现在 KernelHypot 已定义，可以正常调用
        asc_vf_call<AbsComplexVf::KernelHypot<U, T>>(dim3{1024, 1, 1}, dstAddr, srcAddr, count);
#endif
    }
};

}  // namespace AbsComplexVf

template <typename U, typename T = float>
struct AbscomplexDag {
    using OpCopyIn0 = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpResult = Bind<AbsComplexVf::AbscomplexCustom<T, U>, OpCopyIn0>;
    using OpCopyOut = Bind<Vec::CopyOut<T>, Placeholder::Out0<T>, OpResult>;

    using Outputs = Elems<OpCopyOut>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};

#endif  // CANN_CUSTOM_OPS_ABS_DAG_COMPLEX_H