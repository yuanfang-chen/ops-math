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
 */

#ifndef TOP_K_V2_TILING_DATA_H
#define TOP_K_V2_TILING_DATA_H

#include <cstdint>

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
};

#endif  // TOP_K_V2_TILING_DATA_H
