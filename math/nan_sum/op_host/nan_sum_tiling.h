/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_BUILT_IN_OP_TILING_RUNTIME_NAN_SUM_H
#define OPS_BUILT_IN_OP_TILING_RUNTIME_NAN_SUM_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(NanSumTilingData)
    // 基础参数
    TILING_DATA_FIELD_DEF(uint32_t, totalLength);      // 输入总元素数
    TILING_DATA_FIELD_DEF(uint32_t, a1Length);         // A1 维度长度
    TILING_DATA_FIELD_DEF(uint32_t, rLength);          // R 维度长度
    TILING_DATA_FIELD_DEF(uint32_t, a0Length);         // A0 维度长度

    // 多核切分参数
    TILING_DATA_FIELD_DEF(uint32_t, blockDim);         // 使用的 AI Core 数量
    TILING_DATA_FIELD_DEF(uint32_t, a0Outer);          // A0 维度外层切分数
    TILING_DATA_FIELD_DEF(uint32_t, tileA0Len);        // 每个 tile 的 A0 长度
    TILING_DATA_FIELD_DEF(uint32_t, tilesPerCore);     // 每个 AI Core 处理的 tile 数
    TILING_DATA_FIELD_DEF(uint32_t, tailCoreTiles);    // 尾核处理的 tile 数

    // 模式标识
    TILING_DATA_FIELD_DEF(uint8_t,  templateType);     // 0: AR, 1: ARA
    TILING_DATA_FIELD_DEF(uint8_t,  loadMode);        // 0: 全载, 1: 分载
    TILING_DATA_FIELD_DEF(uint8_t,  dtype);           // 0: FP16, 1: FP32

    // 分载模式参数
    TILING_DATA_FIELD_DEF(uint32_t, rChunkSize);       // 分载时每次处理的 R 行数
    TILING_DATA_FIELD_DEF(uint32_t, rChunkCount);      // 分载的 chunk 数量

    // Mask buffer 大小（在 Tiling 中计算，传递给 Kernel 使用）
    TILING_DATA_FIELD_DEF(uint32_t, maskBufSize);      // NaN mask buffer 大小（字节，32 字节对齐）

    // 多轴归约参数（v1.6 新增）
    TILING_DATA_FIELD_DEF(uint8_t,  dimsCount);        // 归约轴数量（单轴为1，多轴>1）
    TILING_DATA_FIELD_DEF_ARR(uint8_t, 8, originalDims);  // 原始归约轴列表（排序后）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(NanSum, NanSumTilingData)

struct NanSumCompileInfo {
    uint64_t aivNum = 32;                         // AIV核数（动态获取）
    uint64_t sysWorkspaceSize = 0;                // 系统WorkSpace大小（NanSum 不需要）
    uint64_t ubSize = 196608;                     // UB大小
};
} // namespace optiling

#endif // OPS_BUILT_IN_OP_TILING_RUNTIME_NAN_SUM_H
