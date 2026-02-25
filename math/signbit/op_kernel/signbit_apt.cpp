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
 * \file signbit_apt.cpp
 * \brief signbit. kernel
 */

#include "kernel_operator.h"
#include "arch35/signbit_float_dag.h"
#include "arch35/signbit_integral_dag.h"
#include "arch35/signbit_tiling_struct.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace Ops::Base;
using namespace AscendC;

template <uint64_t schMode>
__global__ __aicore__ void signbit(GM_ADDR x1, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if constexpr (std::is_same<DTYPE_X1, bool>::value) {
        using OpDag = SignbitIntegralOp::SignbitIntegralCompute<int8_t>::OpDag;
        ElementwiseSch<schMode, OpDag> sch(tiling);
        sch.Process(x1,y);
    } else if (IsIntegralType(DTYPE_X1)) {
        using OpDag = SignbitIntegralOp::SignbitIntegralCompute<DTYPE_X1>::OpDag;
        ElementwiseSch<schMode, OpDag> sch(tiling);
        sch.Process(x1,y);
    } else {
        using OpDag = SignbitFloatOp::SignbitFloatCompute<DTYPE_X1>::OpDag;
        ElementwiseSch<schMode, OpDag> sch(tiling);
        sch.Process(x1,y);
    }
}