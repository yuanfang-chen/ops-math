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
 * \file ger_v2.cpp
 * \brief
*/

#include "ger_v2.h"

enum class GerV2TilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_HALF = 1,
    TILING_KEY_EXAMPLE_INT32 = 2,
    TILING_KEY_EXAMPLE_INT16 = 3,
};

template <uint32_t schMode>
__global__ __aicore__ void ger_v2(GM_ADDR x, GM_ADDR y, GM_ADDR A,GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GerV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(GerV2TilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(GerV2TilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        NsGerV2::GerV2<float> op; // 算子kernel实例获取
        op.Init(x, y, A,z, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(GerV2TilingKey::TILING_KEY_EXAMPLE_HALF)) {
        NsGerV2::GerV2<half> op; // 算子kernel实例获取
        op.Init(x, y,A, z, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(GerV2TilingKey::TILING_KEY_EXAMPLE_INT32)) {
        NsGerV2::GerV2<int32_t> op; // 算子kernel实例获取
        op.Init(x, y,A, z, &tilingData);        // 算子kernel实例初始化
        op.Process();                         // 算子kernel实例执行
    }
    else if constexpr (schMode == static_cast<uint32_t>(GerV2TilingKey::TILING_KEY_EXAMPLE_INT16)) {
        NsGerV2::GerV2<int16_t> op; // 算子kernel实例获取
        op.Init(x, y,A, z, &tilingData);      // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
}
