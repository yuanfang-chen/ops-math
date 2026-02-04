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
 * \file matrix_set_diag_apt.cpp
 * \brief MatrixSetDiag implementation
 */

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

#include "arch35/matrix_set_diag_smallw.h"

extern "C" __global__ __aicore__ void matrix_set_diag(
    GM_ADDR x, GM_ADDR diagonal, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MatrixSetDiagSimtTilingData);
    TPipe pipe;

    if (TILING_KEY_IS(TILING_KEY_SMALLW)) {
        matrix_set_diag_smallw(x, diagonal, y, tiling, &pipe);
    }

}

extern "C" __aicore__ inline void matrix_set_diag_smallw(GM_ADDR x, GM_ADDR diagonal, GM_ADDR y, GM_ADDR tiling, TPipe* pipe) {
    GET_TILING_DATA_WITH_STRUCT(PadACTilingData, tilingData, tiling);
    if constexpr (sizeof(DTYPE_X_) == sizeof(int8_t)) {
        MatrixSetDiagSmallWScatter<uint8_t, KEY> op(&pipe);
        op.Init(x, diagonal, y, &tilingData);
        op.Process();
    } else if constexpr (sizeof(DTYPE_X_) == sizeof(int16_t)) {
        MatrixSetDiagSmallWScatter<uint16_t, KEY> op(&pipe);
        op.Init(x, diagonal, y, &tilingData);
        op.Process();
    } else if constexpr (sizeof(DTYPE_X_) == sizeof(int32_t)) {
        MatrixSetDiagSmallWScatter<uint32_t, KEY> op(&pipe);
        op.Init(x, diagonal, y, &tilingData);
        op.Process();
    } else if constexpr (sizeof(DTYPE_X_) == sizeof(int64_t)) {
        MatrixSetDiagSmallWScatter<uint64_t, KEY> op(&pipe);
        op.Init(x, diagonal, y, &tilingData);
        op.Process();
    }

}

