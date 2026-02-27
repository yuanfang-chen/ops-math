/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file hard_swish_apt.cpp
 * \brief hard_swish(x) = x * clamp(x + 3, 0, 6) / 6
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "arch32/hard_swish_dag.h"
#include "arch32/hard_swish_tiling_struct.h"
#include "atvoss/elewise/elewise_sch.h"

using namespace AscendC;
using namespace HardSwishNs;

constexpr uint64_t HARD_SWISH_TILING_KEY_FP16 = 101;
constexpr uint64_t HARD_SWISH_TILING_KEY_FP32 = 102;

template <uint64_t schMode, uint64_t dType>
__global__ __aicore__ void hard_swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(HardSwishTilingData);
    GET_TILING_DATA_WITH_STRUCT(HardSwishTilingData, tilingData, tiling);
    TPipe pipe;
    
    if constexpr (dType == HARD_SWISH_TILING_KEY_FP16) {
        ElementwiseSch<schMode, HardSwishDag<half>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    } else if constexpr (dType == HARD_SWISH_TILING_KEY_FP32) {
        ElementwiseSch<schMode, HardSwishDag<float>::OpDag> sch(&(tilingData.baseTiling), &pipe);
        sch.Init(x, y);
        sch.Process();
    }
    return;
}
