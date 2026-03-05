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
 * \file reduce_sum_without_none_tiling_key.h
 * \brief tiling key defination for reduce_sum_without_none
 */

#ifndef REDUCE_SUM_WITHOUT_NONE_TILING_KEY_H
#define REDUCE_SUM_WITHOUT_NONE_TILING_KEY_H

#include "register/tilingdata_base.h"

namespace optiling {

// 模板参数定义
// D_T_X: 数据类型 (half=0, float=1, bfloat16_t=2)
// PATTERN: 归约模式 (AR=0, ARA=1)
// IS_SPLIT: 载入模式 (FULL_LOAD=0, SPLIT=1)

BEGIN_TILING_DATA_DEF(ReduceSumWithoutNoneTilingData)
    // 3D 抽象参数
    TILING_DATA_FIELD_DEF(uint64_t, a1Dim);           // 外层循环次数
    TILING_DATA_FIELD_DEF(uint64_t, rDim);            // 归约维度大小
    TILING_DATA_FIELD_DEF(uint64_t, a0Dim);           // 内层循环次数（AR 模式为 1）
    
    // 计算参数
    TILING_DATA_FIELD_DEF(uint64_t, totalLength);     // 总元素数
    TILING_DATA_FIELD_DEF(uint64_t, rLength);         // 归约维度实际长度
    TILING_DATA_FIELD_DEF(uint64_t, rLengthAlign);    // 归约维度对齐后长度
    
    // 多核切分参数
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);        // 使用的核数
    TILING_DATA_FIELD_DEF(uint32_t, rowsPerCore);     // 每个 Core 处理的行数（AR 模式）
    TILING_DATA_FIELD_DEF(uint32_t, tilesPerCore);    // 每个 Core 处理的 tile 数（ARA 模式）
    
    // 归约轴信息
    TILING_DATA_FIELD_DEF(uint32_t, axisNum);         // 归约轴数量
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 8, axes);     // 归约轴数组（最多 8 个）
    
    // Shape 信息
    TILING_DATA_FIELD_DEF(uint32_t, xRank);           // 输入 rank
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 8, xShape);   // 输入 shape
    TILING_DATA_FIELD_DEF(uint32_t, yRank);           // 输出 rank
    TILING_DATA_FIELD_DEF_ARR(uint32_t, 8, yShape);   // 输出 shape
    
    // 其他参数
    TILING_DATA_FIELD_DEF(bool, keepDims);            // 是否保持维度
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ReduceSumWithoutNone, ReduceSumWithoutNoneTilingData)

}  // namespace optiling

#endif  // REDUCE_SUM_WITHOUT_NONE_TILING_KEY_H
