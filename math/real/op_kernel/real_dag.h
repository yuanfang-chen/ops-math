/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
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

using namespace AscendC;

namespace RealNs {

// Simple Real operation using for loop (element-wise)
template <typename T>
struct RealOp {
    __aicore__ static void Process(LocalTensor<T>& dst, LocalTensor<T>& src, uint32_t count)
    {
#ifdef __CCE_AICORE__
        for (uint32_t i = 0; i < count; i++) {
            T val = src.GetValue(i);
            dst.SetValue(i, val);
        }
#endif
    }
};

} // namespace RealNs

#endif // REAL_DAG_H
