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
 * \file split_v_tiling_data.h
 * \brief tiling data struct
 */
#ifndef __SPLIT_V_TILLING_DATA_H__
#define __SPLIT_V_TILLING_DATA_H__
#include <cstdint>
#include "kernel_tiling.h"

struct SplitVTilingData {
    uint64_t totalLength;
    uint32_t splitDim;
    uint64_t formerCoreLength;
    uint64_t tailCoreLength;
    uint32_t tileLoopNum;
    uint32_t lastTileLength;
    uint32_t tileLength;
    uint32_t lastCoreTileLoopNum;
    uint32_t lastCoreLastTileLength;
    uint32_t lastCoreTileLength;


    uint64_t innerLength;
    uint64_t outerLength;
    uint64_t totalInnerLength;

    bool enabledMultiMove;
    

    uint64_t needCoreNum;
    uint32_t splitNum;
    uint64_t splitSizes[61]; //61 is the maximum of num
    
    //mode 2
    uint64_t needCoreNumArr[61]; 
    uint64_t eachCoreLengthArr[61];
    uint64_t lastCoreLengthArr[61];
    uint32_t tileLoopNumArr[61];
    uint32_t lastCoreTileLoopNumArr[61];
    uint32_t lastTileLengthArr[61];
    uint32_t lastCoreLastTileLengthArr[61];
    uint64_t baseOffsetArr[61];

    //mode 8
    uint64_t outerLoop;
    uint64_t outerTail;
    uint64_t blockNum;
    uint64_t formerAssignmentNum;
    uint64_t tailAssignmentNum2;


    //mode3
    uint64_t eachBaseSplitNumArr[61];
    uint64_t eachBaseSplitOffsetArr[61];
    uint32_t splitSubModeArr[61];
    uint64_t formerOuterLoopRowNumArr[61];
    uint64_t tailOuterLoopRowNumArr[61];
    uint64_t outerNumArr[61];
    uint64_t tailNumArr[61];
    uint32_t tileLengthArr[61];
    uint32_t lastCoreTileLengthArr[61];
    // const uint32_t *lastTileLengthArr;
    // const uint32_t *lastCoreLastTileLengthArr;

    //mode6
    uint64_t maxSeg;
    uint64_t lastCoreLastSegCount;
    uint64_t lastCorelastRowCount;
    uint64_t shareBufferLength;
    ConfusionTransposeTiling confusionTransposeTilingData;
};
#endif
