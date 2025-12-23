/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file abs.cpp
 * \brief
 */

#include "abs.h"

enum class AbsTilingKey : uint32_t
{
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_INT32 = 2,
    TILING_KEY_INT64 = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void abs(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(AbsTilingData);
    GET_TILING_DATA_WITH_STRUCT(AbsTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(AbsTilingKey::TILING_KEY_FLOAT)) {
        NsAbs::Abs<float> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(AbsTilingKey::TILING_KEY_FLOAT16)) {
        NsAbs::Abs<half> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(AbsTilingKey::TILING_KEY_INT32)) {
        NsAbs::Abs<int32_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(AbsTilingKey::TILING_KEY_INT64)) {
        NsAbs::Abs<int64_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
}

