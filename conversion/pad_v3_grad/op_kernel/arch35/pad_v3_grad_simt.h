/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file pad_v3_grad_simt.h
 * \brief pad_v3_grad_simt
 */
#ifndef ASCENDC_PAD_GRAD_SIMT_H
#define ASCENDC_PAD_GRAD_SIMT_H

#include "pad_v3_grad_constant_simt.h"

namespace PadV3Grad {
template <typename T>
__aicore__ inline void ConstantSIMTKernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA_WITH_STRUCT(PadV3GradACTilingData, tilingData, tiling);
    if constexpr (sizeof(T) == sizeof(int32_t)) {
        PadV3GradConstantSimt<int32_t> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint32_t, int32_t>(tiling);
    } else if constexpr (sizeof(T) == sizeof(int64_t)) {
        PadV3GradConstantSimt<int64_t> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint32_t, int32_t>(tiling);
    } else if constexpr (sizeof(T) == sizeof(int8_t)) {
        PadV3GradConstantSimt<int8_t> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint32_t, int32_t>(tiling);
    } else {
        PadV3GradConstantSimt<T> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint32_t, int32_t>(tiling);
    }
}

template <typename T>
__aicore__ inline void ConstantSIMTHugeKernel(GM_ADDR x, GM_ADDR y, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA_WITH_STRUCT(PadV3GradACTilingData, tilingData, tiling);
    if constexpr (sizeof(T) == sizeof(int32_t)) {
        PadV3GradConstantSimt<int32_t> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint64_t, int64_t>(tiling);
    } else if constexpr (sizeof(T) == sizeof(int64_t)) {
        PadV3GradConstantSimt<int64_t> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint64_t, int64_t>(tiling);
    } else if constexpr (sizeof(T) == sizeof(int8_t)) {
        PadV3GradConstantSimt<int8_t> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint64_t, int64_t>(tiling);
    } else {
        PadV3GradConstantSimt<T> op;
        op.Init(x, y, &tilingData);
        op.template Process<uint64_t, int64_t>(tiling);
    }
}

} // namespace PadV3Grad

#endif
