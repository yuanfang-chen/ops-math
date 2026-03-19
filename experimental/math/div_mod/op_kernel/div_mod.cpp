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
 * \file div_mod.cpp
 * \brief
 */

/*
 * 目的：Kernel 入口与 tiling-key 分发。
 * 原因：运行时选择 FP32/FP16 的 Kernel 实现。
 * 时间：2026-01-23。
 */

#include "div_mod.h"

enum class DivModTilingKey : uint32_t {
    TILING_KEY_FP32 = DIV_MOD_TPL_SCH_MODE_FP32,
    TILING_KEY_FP16 = DIV_MOD_TPL_SCH_MODE_FP16,
};

template <uint32_t schMode>
__global__ __aicore__ void div_mod(GM_ADDR x, GM_ADDR y, GM_ADDR q, GM_ADDR r, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(DivModTilingData);
    GET_TILING_DATA_WITH_STRUCT(DivModTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(DivModTilingKey::TILING_KEY_FP32)) {
        NsDivMod::DivMod<float> op;
        op.Init(x, y, q, r, &tilingData);
        op.Process();
    }
    if constexpr (schMode == static_cast<uint32_t>(DivModTilingKey::TILING_KEY_FP16)) {
        NsDivMod::DivMod<half> op;
        op.Init(x, y, q, r, &tilingData);
        op.Process();
    }
}
