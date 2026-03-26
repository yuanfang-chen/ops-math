/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef REDUCE_NANSUM_TILING_DEF_H
#define REDUCE_NANSUM_TILING_DEF_H

#include "kernel_tiling/kernel_tiling.h"

#include <cstdint>
#include <cstring>

#define __CCE_UT_TEST__


struct ReduceNansumTilingData {
  uint32_t smallCoreDataNum = 0;
  uint32_t bigCoreDataNum = 0;
  uint32_t finalBigTileNum = 0;
  uint32_t finalSmallTileNum = 0;
  uint32_t tileDataNum = 0;
  uint32_t smallTailDataNum = 0;
  uint32_t bigTailDataNum = 0;
  uint32_t tailBlockNum = 0;
  uint32_t dataTypeId = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t axes = 0;
  uint32_t keepdims = 0;
};

inline void IReduceNansumTilingData(uint8_t* tiling, ReduceNansumTilingData* const_data)
{
    memcpy(const_data, tiling, sizeof(ReduceNansumTilingData));
}

#define GET_TILING_DATA(tilingData, tilingPointer)                            \
  ReduceNansumTilingData tilingData;                           \
  IReduceNansumTilingData(tilingPointer, &tilingData)
#endif
