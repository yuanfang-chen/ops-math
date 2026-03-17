/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file nan_sum_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _NAN_SUM_TILING_DATA_H_
#define _NAN_SUM_TILING_DATA_H_

struct NanSumTilingData {
    // 基础参数
    uint32_t totalLength = 0;      // 输入总元素数
    uint32_t a1Length = 0;         // A1 维度长度
    uint32_t rLength = 0;          // R 维度长度
    uint32_t a0Length = 0;          // A0 维度长度

    // 多核切分参数
    uint32_t blockDim = 0;         // 使用的 AI Core 数量
    uint32_t a0Outer = 0;          // A0 维度外层切分数
    uint32_t tileA0Len = 0;        // 每个 tile 的 A0 长度
    uint32_t tilesPerCore = 0;     // 每个 AI Core 处理的 tile 数
    uint32_t tailCoreTiles = 0;    // 尾核处理的 tile 数

    // 模式标识
    uint8_t  templateType = 0;     // 0: AR, 1: ARA
    uint8_t  loadMode = 0;         // 0: 全载, 1: 分载
    uint8_t  dtype = 0;            // 0: FP16, 1: FP32

    // 分载模式参数
    uint32_t rChunkSize = 0;       // 分载时每次处理的 R 行数
    uint32_t rChunkCount = 0;      // 分载的 chunk 数量

    // Mask buffer 大小
    uint32_t maskBufSize = 0;      // NaN mask buffer 大小（字节，32 字节对齐）

    // 多轴归约参数（v1.6 新增）
    uint8_t  dimsCount = 1;        // 归约轴数量（单轴为1，多轴>1）
    uint8_t  originalDims[8] = {0}; // 原始归约轴列表（排序后），用于多轮归约
};

#endif
