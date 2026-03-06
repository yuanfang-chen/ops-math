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
 * @file my_apply_adam_w_tiling_data.h
 * @brief Tiling data structure for my_apply_adam_w operator
 */

#ifndef OP_KERNEL_MY_APPLY_ADAM_W_TILING_DATA_H_
#define OP_KERNEL_MY_APPLY_ADAM_W_TILING_DATA_H_

#include <cstdint>

struct MyApplyAdamWTilingData {
    int64_t totalLength;       // Total number of elements
    int64_t tileNum;           // Number of tiles
    int64_t tileLength;         // Length per tile
    float lr;                   // Learning rate
    float beta1;                // First moment decay coefficient
    float beta2;                // Second moment decay coefficient
    float eps;                  // Numerical stability term
    float weight_decay;         // Weight decay coefficient
    float beta1_power;          // beta1^t
    float beta2_power;         // beta2^t
    int64_t tilingKey;         // Tiling key for dtype selection
};

#endif // OP_KERNEL_MY_APPLY_ADAM_W_TILING_DATA_H_
