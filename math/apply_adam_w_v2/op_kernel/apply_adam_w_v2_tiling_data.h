/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#ifndef APPLY_ADAM_W_V2_TILING_DATA_H
#define APPLY_ADAM_W_V2_TILING_DATA_H

struct ApplyAdamWV2TilingData {
    int64_t totalLength;      // 总元素个数
    int64_t tileNum;          // 每个 Core 内部的 tile 数量
    float lr;                 // 学习率
    float beta1;              // 一阶动量衰减系数
    float beta2;              // 二阶动量衰减系数
    float eps;                // 数值稳定性项
    float weight_decay;       // 权重衰减系数
    float beta1_power;        // β1^t
    float beta2_power;        // β2^t
};

#endif // APPLY_ADAM_W_V2_TILING_DATA_H
