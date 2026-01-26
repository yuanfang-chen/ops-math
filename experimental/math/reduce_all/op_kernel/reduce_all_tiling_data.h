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
 * \brief ReduceAll tiling data structure definition
 *
 * TilingData 是 Host 与 Device 之间的"契约"，包含 Kernel 执行所需的全部信息。
 */

#ifndef REDUCE_ALL_TILING_DATA_H_
#define REDUCE_ALL_TILING_DATA_H_

#include <cstdint>

struct ReduceAllTilingData {
    // ========== 基础信息 ==========
    uint64_t totalInputSize;   // 输入张量总元素数
    uint64_t totalOutputSize;  // 输出张量总元素数
    uint64_t reduceSize;       // 每个 output 需要聚合的元素数

    // ========== 8D 规范化 Shape ==========
    uint32_t dims[8];

    // 格式标志
    uint32_t isKRKR;  // 1: KRKRKRKR 格式, 0: RKRKRKRK 格式

    // ========== 切分信息 ==========
    uint32_t tileSize;         // 每个 Tile 的元素数量
    uint32_t splitAxisIndex;   // 切分轴在 dims 中的索引（0-7）
    uint32_t splitAxisOuter;   // 切分轴分解后的外层大小 C1
    uint32_t splitAxisInner;   // 切分轴分解后的内层大小 C2
    uint32_t totalTileCount;   // 总 Tile 数量

    // ========== Tile 内部结构 ==========
    uint32_t tileKSize;  // 每个 Tile 内的 K 维度乘积（输出元素数）
    uint32_t tileRSize;  // 每个 Tile 内的 R 维度乘积（每个输出的聚合数）

    // 切分点左侧的信息
    uint32_t leftKSize;  // 切分点左侧 K 维度乘积（独立的 Tile 组数）
    uint32_t leftRSize;  // 切分点左侧 R 维度乘积（同组 Tile 需聚合次数）

    // ========== 核间分配 ==========
    uint32_t coreNum;    // 使用的核心数

    // ========== 特殊情况标志 ==========
    uint32_t isAllReduce;   // 全规约模式
    uint32_t isEmptyInput;  // 输入 shape 包含 0

    // ========== 对齐信息 ==========
    uint32_t tileSizeAligned;    // 对齐到 32 字节后的 Tile 大小
    uint32_t rightPadding;       // 右侧填充元素数
    uint32_t outputSizeAligned;  // 输出大小对齐到 32
};

#endif  // REDUCE_ALL_TILING_DATA_H_