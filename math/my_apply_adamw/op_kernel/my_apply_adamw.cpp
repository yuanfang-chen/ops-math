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
 * \file my_apply_adamw.cpp
 * \brief AdamW 优化器 Kernel 入口
 */

#include "my_apply_adamw.h"

enum class MyApplyAdamwTilingKey : uint32_t
{
    TILING_KEY_FP32 = 0,   // FP32 模式
    TILING_KEY_FP16 = 1,   // FP16 模式
    TILING_KEY_BF16 = 2,   // BF16 模式
};

template <uint32_t schMode>
__global__ __aicore__ void my_apply_adamw(
    GM_ADDR var, GM_ADDR grad, GM_ADDR exp_avg, GM_ADDR exp_avg_sq,
    GM_ADDR var_out, GM_ADDR exp_avg_out, GM_ADDR exp_avg_sq_out,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MyApplyAdamwTilingData);
    GET_TILING_DATA_WITH_STRUCT(MyApplyAdamwTilingData, tilingData, tiling);
    
    if constexpr (schMode == static_cast<uint32_t>(MyApplyAdamwTilingKey::TILING_KEY_FP32)) {
        NsMyApplyAdamw::MyApplyAdamw<float> op;
        op.Init(var, grad, exp_avg, exp_avg_sq, var_out, exp_avg_out, exp_avg_sq_out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MyApplyAdamwTilingKey::TILING_KEY_FP16)) {
        NsMyApplyAdamw::MyApplyAdamw<half> op;
        op.Init(var, grad, exp_avg, exp_avg_sq, var_out, exp_avg_out, exp_avg_sq_out, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(MyApplyAdamwTilingKey::TILING_KEY_BF16)) {
        NsMyApplyAdamw::MyApplyAdamw<bfloat16_t> op;
        op.Init(var, grad, exp_avg, exp_avg_sq, var_out, exp_avg_out, exp_avg_sq_out, &tilingData);
        op.Process();
    }
}
