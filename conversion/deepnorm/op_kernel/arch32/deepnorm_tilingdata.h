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
 * \file deepnorm_tilingdata.h
 * \brief tiling data struct
 */

#ifndef _DEEPNORM_TILING_DATA_H_
#define _DEEPNORM_TILING_DATA_H_

struct DeepnormTilingData {
    int64_t totalElements = 0;    // 总元素数
    int64_t a1Elements = 0;       // A1 维度（归约前的维度乘积）
    int64_t reduceElements = 0; // R 维度（归约维度）
    int64_t a0Elements = 0;       // A0 维度（归约后的维度乘积）
    float alpha = 0.3f;           // 融合系数
    float epsilon = 1e-6f;        // 数值稳定性参数
    int64_t blockFactor = 0;      // 每个核处理的 A1 切片数
    int64_t ubFactor = 0;         // UB 切分因子
};
#endif
