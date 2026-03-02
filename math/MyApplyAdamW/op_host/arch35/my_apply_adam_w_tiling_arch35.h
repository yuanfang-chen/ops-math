/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_tiling_arch35.h
 * \brief MyApplyAdamW tiling header for arch35
 */

#ifndef MY_APPLY_ADAM_W_TILING_ARCH35_H
#define MY_APPLY_ADAM_W_TILING_ARCH35_H

namespace optiling {

// TilingKey 定义，用于区分不同场景的 tiling 策略
enum MyApplyAdamWTilingKey : uint32_t {
    TILING_KEY_SMALL = 0,   // 小数据量
    TILING_KEY_MEDIUM = 1,  // 中数据量
    TILING_KEY_LARGE = 2,   // 大数据量
};

struct MyApplyAdamWCompileInfo {
    uint64_t coreNum;
    uint64_t ubSize;
};

} // namespace optiling

#endif // MY_APPLY_ADAM_W_TILING_ARCH35_H