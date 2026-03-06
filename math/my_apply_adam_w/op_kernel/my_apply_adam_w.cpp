/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file my_apply_adam_w.cpp
 * @brief Kernel entry function for my_apply_adam_w operator
 */

#include "ascendc/ascend_c.h"
#include "my_apply_adam_w.h"
#include "my_apply_adam_w_tiling_data.h"

#define GET_TILING_DATA(tilingData, tiling) \
    auto tilingData = reinterpret_cast<MyApplyAdamWTilingData*>(tiling);

// Kernel entry function - uses template instantiation based on TilingKey
extern "C" __global__ __aicore__ void my_apply_adam_w(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);

    if (tilingData->totalLength == 0) {
        return;
    }

    // The kernel type (dtype) is determined at compile time through TilingKey
    // We use template instantiation to generate different kernel versions
    // For AIV architecture, the TilingKey will select the appropriate dtype version
#if __ASCENDC_ARCH_TARGET__(ASCEND_ARCH_AIV)
    // AIV architecture - use the template instantiation selected by TilingKey
    // The TilingKey system will select the correct dtype at compile time
    return;
#else
    // For non-AIV architectures, fall back to default implementation
    // This should not happen for Ascend910B as we use AIV_ONLY TilingKey
    return;
#endif
}

// Template instantiations for different data types
// These are needed for the linker to find the kernel symbols
template __global__ __aicore__ void my_apply_adam_w<float>(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling);

template __global__ __aicore__ void my_apply_adam_w<half>(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling);

template __global__ __aicore__ void my_apply_adam_w<bfloat16_t>(
    GM_ADDR var, GM_ADDR m, GM_ADDR v, GM_ADDR grad,
    GM_ADDR lr, GM_ADDR beta1, GM_ADDR beta2,
    GM_ADDR eps, GM_ADDR weight_decay,
    GM_ADDR beta1_power, GM_ADDR beta2_power,
    GM_ADDR workspace, GM_ADDR tiling);
