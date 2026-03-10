/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_v2_tiling.h
 * \brief Tiling data structure and utilities for my_apply_adam_w_v2 operator
 */

#ifndef MY_APPLY_ADAM_W_V2_TILING_H
#define MY_APPLY_ADAM_W_V2_TILING_H

#include <cstdint>
#include "register/tilingdata_base.h"

namespace optiling {

// CompileInfo structure for TilingParse - provides platform info at compile time
struct MyApplyAdamWV2CompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

// TilingKey definitions for different data types
const int64_t TILING_KEY_FP32 = 0;
const int64_t TILING_KEY_FP16 = 1;
const int64_t TILING_KEY_BF16 = 2;

BEGIN_TILING_DATA_DEF(MyApplyAdamWV2TilingData)
    // Multi-core tiling parameters
    TILING_DATA_FIELD_DEF(int64_t, totalNum);           // Total number of elements
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);        // Number of cores used
    TILING_DATA_FIELD_DEF(int64_t, blockFactor);        // Elements per core
    TILING_DATA_FIELD_DEF(int64_t, ubFactor);           // Elements per UB iteration
    
    // Hyperparameters (passed via Attr, stored in tiling)
    TILING_DATA_FIELD_DEF(float, lr);                   // Learning rate
    TILING_DATA_FIELD_DEF(float, beta1);                // Beta1 decay rate
    TILING_DATA_FIELD_DEF(float, beta2);                // Beta2 decay rate
    TILING_DATA_FIELD_DEF(float, epsilon);              // Epsilon for numerical stability
    TILING_DATA_FIELD_DEF(float, weightDecay);          // Weight decay coefficient
    
    // Boolean flags (passed as int64_t)
    TILING_DATA_FIELD_DEF(int64_t, amsgrad);            // Use AMSGrad variant
    TILING_DATA_FIELD_DEF(int64_t, maximize);           // Maximize objective
    
    // TilingKey for data type
    TILING_DATA_FIELD_DEF(int64_t, tilingKey);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MyApplyAdamWV2, MyApplyAdamWV2TilingData)

// Tiling parameters structure (for internal use in tiling implementation)
struct MyApplyAdamWV2TilingParam {
    int64_t totalNum;
    int64_t usedCoreNum;
    int64_t blockFactor;
    int64_t ubFactor;
    
    float lr;
    float beta1;
    float beta2;
    float epsilon;
    float weightDecay;
    
    bool amsgrad;
    bool maximize;
    
    int64_t tilingKey;
};

}  // namespace optiling

#endif  // MY_APPLY_ADAM_W_V2_TILING_H
