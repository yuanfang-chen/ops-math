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
 * \file reduce_all_tiling_data.h
 * \brief tiling data struct for ReduceAll operator
 */

#ifndef __REDUCE_ALL_TILING_DATA_H__
#define __REDUCE_ALL_TILING_DATA_H__

#include <cstdint>

// 支持的最大维度数
constexpr int32_t MAX_DIM_NUM = 8;

/**
 * @brief ReduceAll Tiling 
 */
struct ReduceAllTilingData {
    // ========== 基础形状参数 ==========
    int64_t totalOutputElements;    // 输出元素总数 = 所有保留轴维度的乘积
    int64_t reduceElements;    // 每次聚合的元素数 = 所有聚合轴维度的乘积

    // ========== 多核划分参数 ==========
    int64_t coreOutputNum;          // 每个核心处理的输出元素数量（均匀分配部分）
    int64_t tailCoreNum;            // 需要额外处理一个输出元素的核心数量（余数分配）

    // ========== Tile 分块参数 ==========
    int64_t tileSize;               // 每个 tile 的大小（元素数）= tileBatchNum * reduceElements
    int64_t tileBatchNum;           // 每个 tile 处理的完整聚合数量（>= 1）

    // 小核的 tile 参数（blockIdx >= tailCoreNum）
    int64_t tileNum;                // 小核的 tile 数量
    int64_t tailTileSize;           // 小核最后一个 tile 的大小

    // 大核的 tile 参数（blockIdx < tailCoreNum）
    int64_t bigCoreTileNum;         // 大核的 tile 数量
    int64_t bigCoreTailTileSize;    // 大核最后一个 tile 的大小

    // ========== 保留轴参数（用于计算 base_offset）==========
    int32_t keptAxisNum;                    // 保留轴数量
    int64_t keptShape[MAX_DIM_NUM];         // 保留轴的形状
    int64_t keptStrides[MAX_DIM_NUM];       // 保留轴的步长（在原始张量中）

    // ========== 聚合轴参数（用于计算 relative_offset）==========
    int32_t reducedAxisNum;                 // 聚合轴数量
    int64_t reducedShape[MAX_DIM_NUM];      // 聚合轴的形状
    int64_t reducedStrides[MAX_DIM_NUM];    // 聚合轴的步长（在原始张量中）
};

#endif // __REDUCE_ALL_TILING_DATA_H__
