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
 * \file my_apply_adamw_tiling_data.h
 * \brief AdamW 优化器 tiling data 结构
 */

#ifndef MY_APPLY_ADAMW_TILING_DATA_H_
#define MY_APPLY_ADAMW_TILING_DATA_H_

struct MyApplyAdamwTilingData {
    // 数据切分参数
    int64_t totalNum = 0;         // 总元素数
    int64_t blockFactor = 0;      // 每核处理的元素数
    int64_t ubFactor = 0;         // 每次 UB 处理的元素数
    
    // 标量参数（Host 侧预计算）
    float lr = 0.0f;                   // 学习率
    float beta1 = 0.0f;                // 一阶动量系数
    float beta2 = 0.0f;                // 二阶动量系数
    float eps = 0.0f;                  // 数值稳定性项
    float wd = 0.0f;                   // 权重衰减
    float stepSize = 0.0f;             // lr
    float invBiasCorrection1 = 0.0f;   // 1 / (1 - beta1^step)
    float invBiasCorrection2 = 0.0f;   // 1 / (1 - beta2^step)
};

#endif // MY_APPLY_ADAMW_TILING_DATA_H_
