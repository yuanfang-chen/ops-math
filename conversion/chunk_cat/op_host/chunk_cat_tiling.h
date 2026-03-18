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
 * \file transpose_v2_tiling.h
 * \brief
 */

#ifndef TRANSPOSE_V2_TILING_H
#define TRANSPOSE_V2_TILING_H

#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(ChunkCatTilingData)
  TILING_DATA_FIELD_DEF(bool, isAllAlign);
  TILING_DATA_FIELD_DEF(bool, isHalfAlign);
  TILING_DATA_FIELD_DEF(uint32_t, inputNum);
  TILING_DATA_FIELD_DEF(uint32_t, inUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, outUbSize);
  TILING_DATA_FIELD_DEF(uint32_t, blockRowNum);
  TILING_DATA_FIELD_DEF(uint32_t, blockColNum);

  TILING_DATA_FIELD_DEF(uint32_t, ubRowFactor);
  TILING_DATA_FIELD_DEF(uint32_t, ubColFactor);
  TILING_DATA_FIELD_DEF(int64_t, dim);
  TILING_DATA_FIELD_DEF(int64_t, numChunk);
  TILING_DATA_FIELD_DEF(int64_t, outputRow);
  TILING_DATA_FIELD_DEF(int64_t, outputCol);
  TILING_DATA_FIELD_DEF(int64_t, blockRowFactor);
  TILING_DATA_FIELD_DEF(int64_t, blockColFactor);
  TILING_DATA_FIELD_DEF(int64_t, tailBlockRowFactor);
  TILING_DATA_FIELD_DEF(int64_t, tailBlockColFactor);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkCat, ChunkCatTilingData);

struct Tiling4ChunkCatCompileInfo {
    uint32_t coreNum;
    uint64_t ubSizePlatForm;
    uint32_t sysWorkspaceSize;
};
} // namespace optiling
#endif
