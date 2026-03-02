/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_tiling.h
 * \brief MyApplyAdamW tiling header for Ascend910B
 */

#ifndef MY_APPLY_ADAM_W_TILING_H
#define MY_APPLY_ADAM_W_TILING_H

namespace optiling {

// TilingKey 定义 - 9个特化Kernel (3规模 × 3数据类型)
enum MyApplyAdamWTilingKey : uint32_t {
    TILING_KEY_SMALL_F16 = 0,   // 小数据量 + fp16
    TILING_KEY_SMALL_F32 = 1,   // 小数据量 + fp32
    TILING_KEY_SMALL_B16 = 2,   // 小数据量 + bf16
    TILING_KEY_MEDIUM_F16 = 3,  // 中数据量 + fp16
    TILING_KEY_MEDIUM_F32 = 4,  // 中数据量 + fp32
    TILING_KEY_MEDIUM_B16 = 5,  // 中数据量 + bf16
    TILING_KEY_LARGE_F16 = 6,   // 大数据量 + fp16
    TILING_KEY_LARGE_F32 = 7,   // 大数据量 + fp32
    TILING_KEY_LARGE_B16 = 8,   // 大数据量 + bf16
};

// 数据类型标识
enum MyApplyAdamWDType : int64_t {
    DTYPE_FP16 = 0,
    DTYPE_FP32 = 1,
    DTYPE_BF16 = 2,
};

struct MyApplyAdamWCompileInfo {
    uint64_t coreNum;   // 核数 (Ascend910B: 24)
    uint64_t ubSize;    // UB大小 (128KB)
};

// Tiling 数据结构
struct MyApplyAdamWTilingData {
    int64_t totalNum;        // 总元素数
    int64_t blockFactor;     // 每个核处理的元素数
    int64_t ubFactor;        // 每次UB处理的元素数
    int64_t dataType;        // 数据类型标识 (0=fp16, 1=fp32, 2=bf16)
    float lr;                // 学习率
    float beta1;             // 一阶矩衰减率
    float beta2;             // 二阶矩衰减率
    float epsilon;           // 数值稳定性常数
    float weightDecay;       // 权重衰减系数
    int64_t tilingKey;       // 当前tiling选择
};

} // namespace optiling

#endif // MY_APPLY_ADAM_W_TILING_H