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
 * \file ones_like.cpp
 * \brief
 */

#include "ones_like.h"

enum class OnesLikeTilingKey : uint32_t
{
    TILING_KEY_EXAMPLE_FLOAT = 0,
    TILING_KEY_EXAMPLE_INT32 = 1,
    TILING_KEY_EXAMPLE_UINT8 = 2,
    TILING_KEY_EXAMPLE_INT8 = 3,
    TILING_KEY_EXAMPLE_FLOAT16 = 4,
    TILING_KEY_EXAMPLE_BFLOAT16 = 5,
    TILING_KEY_EXAMPLE_BOOL = 6,
};

template <uint32_t schMode>
__global__ __aicore__ void ones_like(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(OnesLikeTilingData);
    GET_TILING_DATA_WITH_STRUCT(OnesLikeTilingData, tilingData, tiling);
    AscendC::TPipe pipe;
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_FLOAT)) {
        NsOnesLike::OnesLike<float> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);     // 算子kernel实例初始化
        op.Process();                   // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_INT32)) {
        NsOnesLike::OnesLike<int32_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);       // 算子kernel实例初始化
        op.Process();                     // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_UINT8)) {
        NsOnesLike::OnesLike<uint8_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);       // 算子kernel实例初始化
        op.Process();                     // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_INT8)) {
        NsOnesLike::OnesLike<int8_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);      // 算子kernel实例初始化
        op.Process();                    // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_FLOAT16)) {
        NsOnesLike::OnesLike<half> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);         // 算子kernel实例初始化
        op.Process();                       // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_BFLOAT16)) {
        NsOnesLike::OnesLike<bfloat16_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);          // 算子kernel实例初始化
        op.Process();                        // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(OnesLikeTilingKey::TILING_KEY_EXAMPLE_BOOL)) {
        NsOnesLike::OnesLike<int8_t> op; // 算子kernel实例获取
        op.Init(x, y, &tilingData, &pipe);    // 算子kernel实例初始化
        op.Process();                  // 算子kernel实例执行
    }
}
