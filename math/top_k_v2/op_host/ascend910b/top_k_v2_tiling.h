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
 * \file top_k_v2_tiling.h
 * \brief TopKV2 ascend910b specialized template TilingData definition
 */

#ifndef TOP_K_V2_TILING_910B_H
#define TOP_K_V2_TILING_910B_H

#include "register/tilingdata_base.h"
#include "tiling/sort/topk_tilingdata.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(TopKV2TilingData910b)
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);
    TILING_DATA_FIELD_DEF(uint32_t, perCoreElements);
    TILING_DATA_FIELD_DEF(uint32_t, tailCoreElements);
    TILING_DATA_FIELD_DEF(uint32_t, numTileDataSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    TILING_DATA_FIELD_DEF(uint32_t, tailTileSize);
    TILING_DATA_FIELD_DEF(uint32_t, mergeStages);
    TILING_DATA_FIELD_DEF(uint32_t, mergeChunkSize);
    TILING_DATA_FIELD_DEF(uint32_t, topkApiTmpSize);
    TILING_DATA_FIELD_DEF_STRUCT(TopkTiling, localTopkTiling);   // LocalTopK tiling
    TILING_DATA_FIELD_DEF_STRUCT(TopkTiling, mergeTopkTiling);   // MergePair tiling
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(TopKV2, TopKV2TilingData910b);

// Note: Do NOT use REGISTER_TILING_DATA_CLASS here.
// arch35/top_k_v2_tiling_arch35.h already registers TopKV2 -> TopKV2TilingDataSimd.
// 910b uses raw struct pattern via GET_TILING_DATA_WITH_STRUCT on kernel side.

struct TopKV2CompileInfo910b {
    uint32_t coreNum = 0;
    uint64_t ubSize = 0;
};

}  // namespace optiling

#endif  // TOP_K_V2_TILING_910B_H
