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
 * \file matmul_v2_compress_dequant.cpp
 * \brief matmul_v2_compress_dequant kernel entry (framework stub, no implementation)
 */
#include "kernel_operator.h"
#include "matmul_v2_compress_dequant_tiling.h"

extern "C" __global__ __aicore__ void matmul_v2_compress_dequant_v2(
    GM_ADDR x1,
    GM_ADDR x2,
    GM_ADDR compress_index,
    GM_ADDR bias,
    GM_ADDR deq_scale,
    GM_ADDR offset_w,
    GM_ADDR out,
    GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tiling_data, tiling);
    SetSysWorkspace(workspace);
    (void)GetUserWorkspace(workspace);
    (void)x1;
    (void)x2;
    (void)compress_index;
    (void)bias;
    (void)deq_scale;
    (void)offset_w;
    (void)out;
    (void)tiling_data;
    // Stub: no kernel implementation yet. Fill in actual compute here.
}
