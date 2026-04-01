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
    uint32_t topKApiTmpSize;
    uint32_t mergeStages;
    uint32_t mergeChunkSize;
    uint32_t padding0;  // align to 8 bytes before TopkTiling

    // TopkTiling struct (96 bytes) for TopK<float> API calls in CoreAggregate/MergePair
    int32_t tkTmpLocalSize;
    int32_t tkAllDataSize;
    int32_t tkInnerDataSize;
    uint32_t tkSortRepeat;
    int32_t tkMrgSortRepeat;
    int32_t tkKAlignFourBytes;
    int32_t tkKAlignTwoBytes;
    int32_t tkMaskOffset;
    int32_t tkMaskVreducev2FourBytes;
    int32_t tkMaskVreducev2TwoBytes;
    int32_t tkMrgSortSrc1offset;
    int32_t tkMrgSortSrc2offset;
    int32_t tkMrgSortSrc3offset;
    int32_t tkMrgSortTwoQueueSrc1Offset;
    int32_t tkMrgFourQueueTailPara1;
    int32_t tkMrgFourQueueTailPara2;
    int32_t tkSrcIndexOffset;
    uint32_t tkCopyUbToUbBlockCount;
    int32_t tkTopkMrgSrc1MaskSizeOffset;
    int32_t tkTopkNSmallSrcIndexOffset;
    uint32_t tkVreduceValMask0;
    uint32_t tkVreduceValMask1;
    uint32_t tkVreduceIdxMask0;
    uint32_t tkVreduceIdxMask1;
    uint16_t tkVreducehalfValMask0;
    uint16_t tkVreducehalfValMask1;
    uint16_t tkVreducehalfValMask2;
    uint16_t tkVreducehalfValMask3;
    uint16_t tkVreducehalfValMask4;
    uint16_t tkVreducehalfValMask5;
    uint16_t tkVreducehalfValMask6;
    uint16_t tkVreducehalfValMask7;
};

#endif  // TOP_K_V2_TILING_DATA_H
