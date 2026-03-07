/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file real_dag.h
 * \brief Real operator DAG implementation for Ascend910B
 */

#ifndef REAL_DAG_H
#define REAL_DAG_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace RealNs {

template <typename T1, typename T2>
struct RealDag {
    __aicore__ static void Op(LocalTensor<T2>& dst, const LocalTensor<T1>& src, uint32_t count)
    {
        if constexpr (std::is_same<T1, complex128>::value) {
            // complex128 -> double: extract real part
            for (uint32_t i = 0; i < count; i++) {
                T2 realVal = src.GetValue(i).real();
                dst.SetValue(i, realVal);
            }
        } else if constexpr (std::is_same<T1, complex64>::value) {
            // complex64 -> float: extract real part
            for (uint32_t i = 0; i < count; i++) {
                T2 realVal = src.GetValue(i).real();
                dst.SetValue(i, realVal);
            }
        } else if constexpr (std::is_same<T1, complex32>::value) {
            // complex32 -> half: extract real part
            for (uint32_t i = 0; i < count; i++) {
                T2 realVal = src.GetValue(i).real();
                dst.SetValue(i, realVal);
            }
        } else {
            // For real types (float16, float, double), real(x) = x (identity)
            for (uint32_t i = 0; i < count; i++) {
                dst.SetValue(i, src.GetValue(i));
            }
        }
    }
};

} // namespace RealNs
#endif // REAL_DAG_H
