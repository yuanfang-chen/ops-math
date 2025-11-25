// op_kernel/floor_div.cpp
/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 */

#include "kernel_operator.h"
#include "tiling/tiling_api.h"

#include "floor_div.h"
#include "floor_div_tiling_data.h"
#include "floor_div_tiling_key.h"

using namespace FloorDivN;

extern "C" __global__ __aicore__
void floor_div(GM_ADDR x, GM_ADDR y, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_VECTOR_CORE);

    FloorDivTilingData td;
    GET_TILING_DATA(td, tiling);
    int64_t totalLength = td.totalLength;

    // 根据 tilingKey（模板枚举）选择数据类型分支
    if (TILING_KEY_IS(FloorDiv, FLOORDIV_TPL_SCH_MODE_FP32)) {
        Kernel<float> op;
        op.Init(x, y, out, totalLength);
        op.Process(0, totalLength);
    } else if (TILING_KEY_IS(FloorDiv, FLOORDIV_TPL_SCH_MODE_FP16)) {
        Kernel<half> op;
        op.Init(x, y, out, totalLength);
        op.Process(0, totalLength);
    } else if (TILING_KEY_IS(FloorDiv, FLOORDIV_TPL_SCH_MODE_BF16)) {
        Kernel<bfloat16_t> op;
        op.Init(x, y, out, totalLength);
        op.Process(0, totalLength);
    } else if (TILING_KEY_IS(FloorDiv, FLOORDIV_TPL_SCH_MODE_INT32)) {
        Kernel<int32_t> op;
        op.Init(x, y, out, totalLength);
        op.Process(0, totalLength);
    } else {
        // 保底走 float32
        Kernel<float> op;
        op.Init(x, y, out, totalLength);
        op.Process(0, totalLength);
    }
}
