/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_HOST_TILE_TILING_H
#define OP_HOST_TILE_TILING_H

#include <cstdint>

constexpr int32_t TILE_MAX_DIM = 8;

struct TileTilingData {
    int32_t numDims;
    int32_t inputShape[TILE_MAX_DIM];
    int32_t multiples[TILE_MAX_DIM];
    int32_t outputShape[TILE_MAX_DIM];
    int32_t inputStrides[TILE_MAX_DIM];
    int32_t outputStrides[TILE_MAX_DIM];
    int32_t totalInputElems;
    int32_t totalOutputElems;
    int32_t elemBytes;
    int32_t blockDim;
    int32_t ubSize;
};

#endif // OP_HOST_TILE_TILING_H
