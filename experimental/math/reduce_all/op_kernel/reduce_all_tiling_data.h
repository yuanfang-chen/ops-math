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

constexpr uint32_t REDUCE_ALL_MAX_FUSED_DIMS = 8;

struct ReduceAllTilingData {
    // ========== 基础信息 ==========
    uint64_t totalInputSize;   // 输入张量总元素数
    uint64_t totalOutputSize;  // 输出张量总元素数

    // ========== 融合后的 Shape 信息 ==========
    uint32_t fusedDimCount;                          // 融合后的维度数量
    uint32_t fusedDims[REDUCE_ALL_MAX_FUSED_DIMS];   // 融合后的各维度大小
    uint32_t fusedAxes[REDUCE_ALL_MAX_FUSED_DIMS];   // 融合后哪些轴是 R 轴 (1=R, 0=K)

    // ========== 基本块信息 ==========
    uint32_t basicBlockSize;    // 基本块大小（元素个数）
    uint32_t innerK;            // 基本块内 K 轴乘积
    uint32_t innerR;            // 基本块内 R 轴乘积
    uint32_t totalBasicBlocks;  // 总基本块数量

    // ========== 切分信息 ==========
    uint32_t tileSize;           // 每个 Tile 的元素数量
    uint32_t blocksPerTile;      // 每个 Tile 包含的基本块数量
    uint32_t splitAxisIndex;     // 切分轴在融合后 dims 中的索引
    uint32_t splitAxisIsReduce;  // 切分轴是否为 R 轴

    // ========== 核间分配 ==========
    uint32_t coreNum;            // 使用的核心数
    uint32_t blocksPerCore;      // 每个核心的基本块数（小核）
    uint32_t largeCoreCount;     // 大核数量（多处理一个基本块）

    // ========== Tile 内部结构 ==========
    uint32_t tileInnerK;         // Tile 内的 K 轴乘积（输出元素数）
    uint32_t tileInnerR;         // Tile 内的 R 轴乘积（每个输出的聚合数）

    // ========== 输出地址计算辅助 ==========
    uint32_t numOuterKAxes;                              // 基本块外 K 轴的数量
    uint32_t outerKDivisors[REDUCE_ALL_MAX_FUSED_DIMS];  // 用于提取各 K 轴坐标的除数
    uint32_t outerKModulos[REDUCE_ALL_MAX_FUSED_DIMS];   // 用于提取各 K 轴坐标的模数
    uint32_t outerKStrides[REDUCE_ALL_MAX_FUSED_DIMS];   // 各 K 轴在 output 中的步长

    // ========== 特殊情况标志 ==========
    uint32_t isAllReduce;    // 全规约模式
    uint32_t isEmptyInput;   // 输入 shape 包含 0

    // ========== 对齐信息 ==========
    uint32_t tileSizeAligned;     // 对齐到 32 字节后的 Tile 大小
    uint32_t innerKAligned;       // innerK 对齐到 32
    uint32_t outputSizeAligned;   // 输出大小对齐到 32
};

#endif  // REDUCE_ALL_TILING_DATA_H_