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
 * \file hypot_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __HYPOT_TILING_DATA_H__
#define __HYPOT_TILING_DATA_H__
#include <cstdint>
struct HypotTilingData {
    uint32_t smallSize;
    uint32_t incSize;
    uint32_t totalSize;
    uint16_t formerNum;
    uint32_t mmInputDims[8];
    uint32_t mmOtherDims[8];
    uint32_t mmOutputDims[8];
    uint8_t nOutputDims;
};
#endif
