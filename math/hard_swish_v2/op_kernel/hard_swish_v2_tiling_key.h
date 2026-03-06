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
 * \file hard_swish_v2_tiling_key.h
 * \brief HardSwishV2 Tiling Key定义
 */
#ifndef HARD_SWISH_V2_TILING_KEY_H
#define HARD_SWISH_V2_TILING_KEY_H

// Tiling Key 定义
enum class HardSwishV2TilingKey : uint32_t {
    TILING_KEY_FLOAT = 0,    // float32
    TILING_KEY_HALF = 1,     // float16
    TILING_KEY_BF16 = 2,     // bfloat16
};

#endif // HARD_SWISH_V2_TILING_KEY_H
