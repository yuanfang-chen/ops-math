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
 * @brief 访存模式枚举
 * 根据数据在内存中的实际布局分类
 */
enum class ReduceAllMemoryMode : uint32_t {
    CONTIGUOUS = 0,  // 第一类：2D 连续访存，axes 包含最后若干个连续维度
    STRIDED = 1,     // 第二类：3D 跳步访存，axes 是中间的连续维度
    ARBITRARY = 2    // 第三类：任意访存，axes 不连续
};

/**
 * @brief 计算模式枚举
 * 根据 reduceSize 与 tile 容量的关系分类
 */
enum class ReduceAllComputeMode : uint32_t {
    BATCH = 0,        // 一次 tile 可以处理一个或多个完整的归约
    LARGE_SINGLE = 1  // 多次 tile 处理一个完整的归约
};

/**
 * @brief ReduceAll Tiling 数据结构
 * 用于从 Host 传递分块参数到 Device
 */
struct ReduceAllTilingData {
    // ========== 基础形状参数 ==========
    int64_t outerSize;      // axes 之前的维度乘积
    int64_t reduceSize;     // axes 中的维度乘积（归约维度）
    int64_t innerSize;      // axes 之后的维度乘积
    int64_t outputSize;     // 输出元素数量 = outerSize * innerSize

    // ========== 多核划分参数 ==========
    int64_t coreNum;           // 使用的核心数量
    int64_t coreOutputNum;     // 每个核心处理的输出元素数量（均匀分配部分）
    int64_t tailCoreNum;       // 需要额外处理一个输出元素的核心数量（余数分配）

    // ========== Tile 分块参数 ==========
    int64_t tileSize;          // 每个 tile 的大小（元素数，按 int8 计算）
    int64_t tileNum;           // 每个核心的 tile 数量
    int64_t tailTileSize;      // 最后一个 tile 的大小

    // ========== 访存模式参数 ==========
    uint32_t memoryMode;       // 访存模式：0-连续，1-跳步，2-任意
    uint32_t computeMode;      // 计算模式：0-批量，1-大单块

    // ========== 跳步模式参数 (STRIDED 模式使用) ==========
    int64_t blockCount;        // 跳步次数
    int64_t blockLen;          // 每次连续搬运长度（字节）
    int64_t srcStride;         // 源数据跳步（字节）
    int64_t dstStride;         // 目标数据跳步（字节）

    // ========== Batch 模式参数 ==========
    int64_t tileBatchNum;      // 每个 tile 处理的完整 reduce 向量数量

    // ========== LargeSingle 模式参数 ==========
    int64_t tileReduceNum;     // 每个 tile 处理的 reduce 元素数量
    int64_t numTilesPerReduce; // 处理一个完整归约需要的 tile 数量
    int64_t lastTileReduceNum; // 最后一个 tile 处理的 reduce 元素数量

    // ========== 对齐参数 ==========
    int64_t alignSize;         // 对齐大小（32B 对齐）

    // ========== 任意模式参数 (ARBITRARY 模式使用) ==========
    int32_t rank;                           // 原始张量维度数
    int64_t shape[MAX_DIM_NUM];             // 原始张量各维度大小
    int64_t strides[MAX_DIM_NUM];           // 原始张量各维度 stride（元素为单位）
    
    int32_t reduceAxisNum;                  // reduce 轴数量
    int32_t reduceAxes[MAX_DIM_NUM];        // reduce 轴索引（已排序）
    int64_t reduceShape[MAX_DIM_NUM];       // reduce 轴对应的维度大小
    int64_t reduceStrides[MAX_DIM_NUM];     // reduce 轴对应的 stride
    
    int32_t outputAxisNum;                  // 输出轴数量（非 reduce 轴）
    int32_t outputAxes[MAX_DIM_NUM];        // 输出轴索引（已排序）
    int64_t outputShape[MAX_DIM_NUM];       // 输出轴对应的维度大小
    int64_t outputStrides[MAX_DIM_NUM];     // 输出轴对应的 stride
};

#endif // __REDUCE_ALL_TILING_DATA_H__
