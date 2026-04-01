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
 * \file top_k_v2_tiling_data.h
 * \brief Kernel-side TilingData structure for ascend910b specialized template.
 *        Binary layout must exactly match host-side TopKV2TilingData910b.
 *
 *        TopkTiling is 112 bytes (28 x uint32_t) as defined by CANN.
 *        TILING_DATA_FIELD_DEF_STRUCT serializes TopkTiling inline after
 *        the scalar fields. We represent them as raw uint32_t arrays here
 *        and reinterpret_cast to TopkTiling on kernel side.
 */

#ifndef TOP_K_V2_TILING_DATA_H
#define TOP_K_V2_TILING_DATA_H

#include <cstdint>

// TopkTiling is 112 bytes = 28 x uint32_t
static constexpr uint32_t TOPK_TILING_U32_COUNT = 28;

struct TopKV2TilingData910bKernel {
    uint32_t coreNum;
    uint32_t perCoreElements;
    uint32_t tailCoreElements;
    uint32_t numTileDataSize;
    uint32_t tileNum;
    uint32_t tailTileSize;
    uint32_t mergeStages;
    uint32_t mergeChunkSize;
    uint32_t topkApiTmpSize;
    uint32_t _padding0;  // alignment padding inserted by TILING_DATA_FIELD_DEF_STRUCT for TopkTiling (8-byte align)
    uint32_t localTopkTilingRaw[TOPK_TILING_U32_COUNT];   // LocalTopK TopkTiling
    uint32_t mergeTopkTilingRaw[TOPK_TILING_U32_COUNT];   // MergePair TopkTiling
};

#endif  // TOP_K_V2_TILING_DATA_H
