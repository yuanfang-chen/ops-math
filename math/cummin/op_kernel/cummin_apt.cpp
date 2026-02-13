/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "arch35/cummin.h"
#include "arch35/cummin_struct.h"
#include "arch35/cummin_tiling_key.h"

__global__ __aicore__ void cummin(GM_ADDR x, GM_ADDR y, GM_ADDR indices, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::TPipe tpipe;
    REGISTER_TILING_DEFAULT(CumminRegbaseTilingData);
    GET_TILING_DATA(tilingData, tiling);
#if (defined(DTYPE_X))
    if (TILING_KEY_IS(0)) {
        Cummin::Cummin<DTYPE_X> op(tpipe);
        op.Init(tilingData, x, indices, y);
        op.ProcessM();
        op.computeReservedM();
    } else if (TILING_KEY_IS(1)) {
        Cummin::Cummin<DTYPE_X> op(tpipe);
        op.Init(tilingData, x, indices, y);
        op.ProcessR();
        op.computeReservedM();
    } else if (TILING_KEY_IS(2)) {
        Cummin::Cummin<DTYPE_X> op(tpipe);
        op.Init(tilingData, x, indices, y);
        op.ProcessN();
        op.computeReservedM();
    }
#endif
}
