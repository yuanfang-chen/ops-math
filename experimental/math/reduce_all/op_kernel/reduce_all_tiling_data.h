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
 * 简化设计：按元素均匀切分，复杂计算逻辑在 Kernel 中处理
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
    uint32_t fusedStrides[REDUCE_ALL_MAX_FUSED_DIMS]; // 融合后各维度在输入中的 stride
    uint32_t fusedAxes[REDUCE_ALL_MAX_FUSED_DIMS];   // 融合后哪些轴是 R 轴 (1=R, 0=K)

    // ========== 输出 Shape 信息 ==========
    uint32_t outputDimCount;                           // 输出的维度数量（仅 K 轴）
    uint32_t outputDims[REDUCE_ALL_MAX_FUSED_DIMS];    // 输出各维度大小
    uint32_t outputStrides[REDUCE_ALL_MAX_FUSED_DIMS]; // 输出各维度的 stride

    // ========== Tile 切分信息 ==========
    uint32_t tileSize;           // 每个 Tile 的最大元素数量
    uint32_t tileSizeAligned;    // 对齐到 32 字节后的 Tile 大小

    // ========== 核间分配 ==========
    uint32_t coreNum;            // 使用的核心数
    uint64_t elementsPerCore;    // 每个核心处理的元素数（小核）
    uint32_t largeCoreCount;     // 大核数量（多处理一个元素段）

    // ========== 特殊情况标志 ==========
    uint32_t isAllReduce;    // 全规约模式（所有轴都是 R）
    uint32_t isNoReduce;     // 无规约模式（所有轴都是 K，直接拷贝）
    uint32_t isEmptyInput;   // 输入 shape 包含 0

    // ========== 模式标识 ==========
    // 用于 Kernel 快速判断计算模式
    // 模式编码：从最内层开始的 KR 模式串
    // 例如：KR=1, RK=2, KRK=3, RKR=4, KRKR=5, RKRK=6, ...
    uint32_t reduceMode;

    // ========== 对齐信息 ==========
    uint32_t outputSizeAligned;   // 输出大小对齐到 32
};

// 规约模式枚举
enum ReduceMode {
    MODE_ALL_REDUCE = 0,  // 全规约
    MODE_NO_REDUCE = 1,   // 无规约（直接拷贝）
    MODE_KR = 2,          // 最内层是 K，然后是 R
    MODE_RK = 3,          // 最内层是 R，然后是 K
    MODE_GENERAL = 4      // 通用模式（多层交错）
};

#endif  // REDUCE_ALL_TILING_DATA_H_