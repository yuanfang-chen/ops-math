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

namespace optiling {

BEGIN_TILING_DATA_DEF(TopKV2TilingData910b)
    TILING_DATA_FIELD_DEF(uint32_t, coreNum);
    TILING_DATA_FIELD_DEF(uint32_t, perCoreElements);
    TILING_DATA_FIELD_DEF(uint32_t, tailCoreElements);
    TILING_DATA_FIELD_DEF(uint32_t, numTileDataSize);
    TILING_DATA_FIELD_DEF(uint32_t, tileNum);
    TILING_DATA_FIELD_DEF(uint32_t, tailTileSize);
    TILING_DATA_FIELD_DEF(uint32_t, topKApiTmpSize);
    TILING_DATA_FIELD_DEF(uint32_t, mergeStages);
    TILING_DATA_FIELD_DEF(uint32_t, mergeChunkSize);
    TILING_DATA_FIELD_DEF(uint32_t, padding0);

    // TopkTiling fields (mirrored from optiling::TopkTiling, 96 bytes total)
    TILING_DATA_FIELD_DEF(int32_t, tkTmpLocalSize);
    TILING_DATA_FIELD_DEF(int32_t, tkAllDataSize);
    TILING_DATA_FIELD_DEF(int32_t, tkInnerDataSize);
    TILING_DATA_FIELD_DEF(uint32_t, tkSortRepeat);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgSortRepeat);
    TILING_DATA_FIELD_DEF(int32_t, tkKAlignFourBytes);
    TILING_DATA_FIELD_DEF(int32_t, tkKAlignTwoBytes);
    TILING_DATA_FIELD_DEF(int32_t, tkMaskOffset);
    TILING_DATA_FIELD_DEF(int32_t, tkMaskVreducev2FourBytes);
    TILING_DATA_FIELD_DEF(int32_t, tkMaskVreducev2TwoBytes);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgSortSrc1offset);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgSortSrc2offset);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgSortSrc3offset);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgSortTwoQueueSrc1Offset);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgFourQueueTailPara1);
    TILING_DATA_FIELD_DEF(int32_t, tkMrgFourQueueTailPara2);
    TILING_DATA_FIELD_DEF(int32_t, tkSrcIndexOffset);
    TILING_DATA_FIELD_DEF(uint32_t, tkCopyUbToUbBlockCount);
    TILING_DATA_FIELD_DEF(int32_t, tkTopkMrgSrc1MaskSizeOffset);
    TILING_DATA_FIELD_DEF(int32_t, tkTopkNSmallSrcIndexOffset);
    TILING_DATA_FIELD_DEF(uint32_t, tkVreduceValMask0);
    TILING_DATA_FIELD_DEF(uint32_t, tkVreduceValMask1);
    TILING_DATA_FIELD_DEF(uint32_t, tkVreduceIdxMask0);
    TILING_DATA_FIELD_DEF(uint32_t, tkVreduceIdxMask1);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask0);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask1);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask2);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask3);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask4);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask5);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask6);
    TILING_DATA_FIELD_DEF(uint16_t, tkVreducehalfValMask7);
END_TILING_DATA_DEF;

// Note: Do NOT use REGISTER_TILING_DATA_CLASS here.
// arch35/top_k_v2_tiling_arch35.h already registers TopKV2 -> TopKV2TilingDataSimd.
// 910b uses raw struct pattern via GET_TILING_DATA_WITH_STRUCT on kernel side.

struct TopKV2CompileInfo910b {
    uint32_t coreNum = 0;
    uint64_t ubSize = 0;
};

}  // namespace optiling

#endif  // TOP_K_V2_TILING_910B_H
