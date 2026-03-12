/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MY_APPLY_ADAM_W_V2_STRUCT_H
#define MY_APPLY_ADAM_W_V2_STRUCT_H

// Tiling parameter structure for kernel
struct MyApplyAdamWV2TilingParam {
    uint32_t totalElements;     // Total number of elements to process
    uint32_t tileNum;           // Number of tiles
    uint32_t tileLength;        // Elements per tile
    uint32_t lastTileLength;    // Elements in last tile
    uint32_t coreNum;           // Number of AI cores to use
    uint32_t ubBlockSize;       // UB block size for alignment
    
    // Hyperparameters for AdamW
    float lr;                   // Learning rate
    float beta1;                // Beta1 for first moment
    float beta2;                // Beta2 for second moment
    float weightDecay;          // Weight decay coefficient
    float epsilon;              // Epsilon for numerical stability
    bool amsgrad;               // Whether to use AMSGrad variant
    bool maximize;              // Whether to maximize objective
};

#endif // MY_APPLY_ADAM_W_V2_STRUCT_H
