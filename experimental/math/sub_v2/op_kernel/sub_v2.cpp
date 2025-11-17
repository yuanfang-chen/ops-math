/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua<@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file sub_v2.cpp
 * \brief
 */

#include "sub_v2.h"

enum class SubV2TilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_INT32 = 1,
    TILING_KEY_EXAMPLE_INT16 = 2,
    TILING_KEY_EXAMPLE_HALF = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void sub_v2(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SubV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(SubV2TilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(SubV2TilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        NsSubV2::SubV2<float> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(SubV2TilingKey::TILING_KEY_EXAMPLE_INT32)) {
        NsSubV2::SubV2<int32_t> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(SubV2TilingKey::TILING_KEY_EXAMPLE_INT16)) {
        NsSubV2::SubV2<int16_t> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(SubV2TilingKey::TILING_KEY_EXAMPLE_HALF)) {
        NsSubV2::SubV2<half> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
}
