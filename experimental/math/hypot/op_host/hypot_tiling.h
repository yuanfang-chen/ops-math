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
 * \file hypot_tiling.h
 * \brief
 */

#ifndef HYPOT_TILING_H
#define HYPOT_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HypotTilingData)
TILING_DATA_FIELD_DEF(uint32_t, smallSize);
TILING_DATA_FIELD_DEF(uint32_t, incSize);
TILING_DATA_FIELD_DEF(uint32_t, totalSize);
TILING_DATA_FIELD_DEF(uint16_t, formerNum);

TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, mmInputDims);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, mmOtherDims);
TILING_DATA_FIELD_DEF_ARR(uint32_t, 4, mmOutputDims);
TILING_DATA_FIELD_DEF(uint8_t, nOutputDims);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Hypot, HypotTilingData)
} // namespace optiling
#endif // HYPOT_TILING_H
