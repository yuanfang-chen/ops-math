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
 * \file reduce_mean_with_count_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_TILLING_DATA_H__
#define __REDUCE_MEAN_WITH_COUNT_TILLING_DATA_H__

#include <cstdint>

static constexpr int64_t MAX_DIM_SIZE = 8;
static constexpr int64_t HALF_MAX_DIM_SIZE = (MAX_DIM_SIZE+1)/2;

static constexpr int BLOCK_SIZE_ALIGN = 32;


struct ReduceMeanWithCountTilingData {
    int reduceDimCount;
    int64_t strideForRDim[HALF_MAX_DIM_SIZE];
    int64_t lenForRDim[HALF_MAX_DIM_SIZE];
    int64_t prodLenForRDim; //< 如果太大需要分多步归约

    int otherDimCount;
    int64_t strideForOtherDim[HALF_MAX_DIM_SIZE];
    int64_t lenForOtherDim[HALF_MAX_DIM_SIZE];
    int64_t prodLenForOtherDim; //< 用于分块
    
    bool keepDims;

    int64_t bigBlockCount;
    int64_t bigBlockLen;
    int64_t smallBlockLen;

    
};
#endif
