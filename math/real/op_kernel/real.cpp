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
 * \file real.cpp
 * \brief Real operator kernel implementation for Ascend910B
 * y = real(x)
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "real_dag.h"
#include "atvoss/elewise/elewise_sch.h"
#include "../op_host/real_tiling.h"

using namespace AscendC;
using namespace RealNs;

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(RealTilingData);
    GET_TILING_DATA_WITH_STRUCT(RealTilingData, tilingData, tiling);

    TPipe pipe;
    if constexpr (std::is_same<DTYPE_X, complex128>::value) {
        ElementwiseSch<0UL, RealDag<complex128, double>::OpDag> sch(&(tilingData), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (std::is_same<DTYPE_X, complex64>::value) {
        ElementwiseSch<0UL, RealDag<complex64, float>::OpDag> sch(&(tilingData), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (std::is_same<DTYPE_X, complex32>::value) {
        ElementwiseSch<0UL, RealDag<complex32, half>::OpDag> sch(&(tilingData), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (std::is_same<DTYPE_X, double>::value) {
        ElementwiseSch<0UL, RealDag<double, double>::OpDag> sch(&(tilingData), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (std::is_same<DTYPE_X, float>::value) {
        ElementwiseSch<0UL, RealDag<float, float>::OpDag> sch(&(tilingData), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (std::is_same<DTYPE_X, half>::value) {
        ElementwiseSch<0UL, RealDag<half, half>::OpDag> sch(&(tilingData), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
    return;
}
