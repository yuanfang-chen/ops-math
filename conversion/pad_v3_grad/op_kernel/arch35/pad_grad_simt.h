/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file pad_circular.h
 * \brief pad_circular
 */
#ifndef ASCENDC_PAD_GRAD_SIMT_H
#define ASCENDC_PAD_GRAD_SIMT_H

#include "pad_grad_constant_simt.h"

namespace PadV3Grad {
template <typename T>
__aicore__ inline void ConstantSIMTKernel(
    GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR tiling)
{
    TPipe pipe;
    GET_TILING_DATA_WITH_STRUCT(PadV3GradACTilingData, tilingData, tiling);
    if constexpr (sizeof(T) == sizeof(int32_t)) {
        PadGradSimt<int32_t> op;
        op.Init(x, paddings, y, &tilingData);
        op.Process(tiling);
    } else if constexpr (sizeof(T) == sizeof(int64_t)) {
        PadGradSimt<int64_t> op;
        op.Init(x, paddings, y, &tilingData);
        op.Process(tiling);
    } else if constexpr (sizeof(T) == sizeof(int8_t)) {
        PadGradSimt<int8_t> op;
        op.Init(x, paddings, y, &tilingData);
        op.Process(tiling);
    } else {
        PadGradSimt<T> op;
        op.Init(x, paddings, y, &tilingData);
        op.Process(tiling);
    }
}

} // namespace PadV3Grad

#endif


// #define CONSTANT_GRAD_SIMT_BRANCH 20000
// #define CONSTANT_GRAD_SIMT_BIG_SIZE_BRANCH 20001

// __aicore__ inline void LaunchKernelPadGradSimt(
//     GM_ADDR x, GM_ADDR paddings, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
// {
//     if (workspace == nullptr) {
//         return;
//     }
//     SetSysWorkspace(workspace);

//     constexpr auto b8 = sizeof(uint8_t);
//     constexpr auto b16 = sizeof(uint16_t);
//     constexpr auto b32 = sizeof(uint32_t);
//     constexpr auto b64 = sizeof(uint64_t);
//     constexpr auto tSize = sizeof(DTYPE_SRC);
//     using DTYPE_SRC_ = std::conditional_t<
//         tSize != b32,
//         std::conditional_t<
//             tSize == b8, uint8_t,
//             std::conditional_t<tSize == b16, uint16_t, std::conditional_t<tSize == b64, uint64_t, DTYPE_SRC>>>,
//         DTYPE_SRC>;

//     KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
//     GET_TILING_DATA_WITH_STRUCT(PadV3GradACTilingData, tilingData, tiling);
//     if (TILING_KEY_IS(CONSTANT_GRAD_SIMT_BRANCH)) {
//         PadGradSimt<DTYPE_SRC_> op;
//         op.Init(x, paddings, y, &tilingData);
//         op.Process<uint32_t>(tiling);
//     } else if (TILING_KEY_IS(CONSTANT_GRAD_SIMT_BIG_SIZE_BRANCH)) {
//         PadGradSimt<DTYPE_SRC_> op;
//         op.Init(x, paddings, y, &tilingData);
//         op.Process<uint64_t>(tiling);
//     }
// }

// #endif