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
 * \file logcumsumexp.cpp
 * \brief Logcumsumexp kernel entry point
 */

#include "logcumsumexp.h"

enum class LogcumsumexpTilingKey : uint32_t {
    TILING_KEY_CONT = 0,      // dim is the last dimension (Continuous Case)
    TILING_KEY_NON_CONT = 1,  // dim is NOT the last dimension (Non-Continuous Case)
};

template <uint32_t mode>
__global__ __aicore__ void logcumsumexp(GM_ADDR input, GM_ADDR out, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(LogcumsumexpTilingData);
    GET_TILING_DATA_WITH_STRUCT(LogcumsumexpTilingData, tilingData, tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);

    if constexpr (mode == static_cast<uint32_t>(LogcumsumexpTilingKey::TILING_KEY_CONT)) {
        // Case: dim is the last dimension. Elements are continuous.
        NsLogcumsumexp::KernelLogcumsumexp<DTYPE_INPUT> op;
        op.Init(input, out, tilingData.batch_size, tilingData.length);
        op.Process();
    } else if constexpr (mode == static_cast<uint32_t>(LogcumsumexpTilingKey::TILING_KEY_NON_CONT)) {
        // Case: dim is NOT the last dimension. Elements are non-continuous.
        NsLogcumsumexp::KernelLogcumsumexpNonCont<DTYPE_INPUT> op;
        op.Init(input, out, tilingData.batch_size, tilingData.length, tilingData.batch_size_vec);
        op.Process();
    }
}
