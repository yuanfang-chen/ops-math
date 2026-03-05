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
 * \file reduce_sum_without_none_tiling_data.h
 * \brief tiling data structure for reduce_sum_without_none
 */

#ifndef REDUCE_SUM_WITHOUT_NONE_TILING_DATA_H
#define REDUCE_SUM_WITHOUT_NONE_TILING_DATA_H

#include <cstdint>

namespace optiling {

// 标准 C++ POD 结构体定义 TilingData
struct ReduceSumWithoutNoneTilingData {
    // 3D 抽象参数
    uint64_t a1Dim;           // 外层循环次数
    uint64_t rDim;            // 归约维度大小
    uint64_t a0Dim;           // 内层循环次数（AR 模式为 1）
    
    // 计算参数
    uint64_t totalLength;     // 总元素数
    uint64_t rLength;         // 归约维度实际长度
    uint64_t rLengthAlign;    // 归约维度对齐后长度
    
    // 多核切分参数
    uint32_t blockDim;        // 使用的核数
    uint32_t rowsPerCore;     // 每个 Core 处理的行数（AR 模式）
    uint32_t tilesPerCore;    // 每个 Core 处理的 tile 数（ARA 模式）
    
    // 归约轴信息
    uint32_t axisNum;         // 归约轴数量
    uint32_t axes[8];         // 归约轴数组（最多 8 个）
    
    // Shape 信息
    uint32_t xRank;           // 输入 rank
    uint32_t xShape[8];       // 输入 shape
    uint32_t yRank;           // 输出 rank
    uint32_t yShape[8];       // 输出 shape
    
    // 其他参数
    bool keepDims;            // 是否保持维度
};

}  // namespace optiling

#endif  // REDUCE_SUM_WITHOUT_NONE_TILING_DATA_H
