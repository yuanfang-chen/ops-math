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
 * \file asin_v3_apt.cpp
 * \brief Kernel entry for asin_v3 operator
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch35/asin_v3_dag.h"
#include "atvoss/elewise/elewise_sch.h"
#include "arch35/asin_v3_tiling_data.h"
#include "arch35/asin_v3_tiling_key.h"

using namespace AscendC;
using namespace AsinV3Ns;

extern "C" __global__ __aicore__ void asin_v3(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(AsinV3TilingData);
    GET_TILING_DATA_WITH_STRUCT(AsinV3TilingData, tilingData, tiling);

    TPipe pipe;

    // 迭代一：仅实现 fp16 分支
    if (TILING_KEY_IS(ASIN_V3_TILING_KEY_FP16)) {
        if constexpr (std::is_same<DTYPE_X, half>::value) {
            ElementwiseSch<0UL, AsinV3Dag<half, half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.Init(x, y);
            sch.Process();
        }
    } else if (TILING_KEY_IS(ASIN_V3_TILING_KEY_FP32)) {
        // 预留 fp32 分支（迭代二实现）
        if constexpr (std::is_same<DTYPE_X, float>::value) {
            ElementwiseSch<0UL, AsinV3Dag<float, float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.Init(x, y);
            sch.Process();
        }
    } else if (TILING_KEY_IS(ASIN_V3_TILING_KEY_BF16)) {
        // 预留 bf16 分支（迭代二实现）
        if constexpr (std::is_same<DTYPE_X, bfloat16_t>::value) {
            ElementwiseSch<0UL, AsinV3Dag<bfloat16_t, float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.Init(x, y);
            sch.Process();
        }
    } else if (TILING_KEY_IS(ASIN_V3_TILING_KEY_DOUBLE)) {
        if constexpr (std::is_same<DTYPE_X, double>::value) {
            ElementwiseSch<0UL, AsinV3Dag<double, double>::OpDag> sch(&(tilingData.baseTiling), &pipe);
            sch.Init(x, y);
            sch.Process();
        }
    }

    return;
}
