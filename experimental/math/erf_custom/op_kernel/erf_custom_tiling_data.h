/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file erf_custom_tiling_data.h
 * \brief tiling data struct
*/
#ifndef ERF_CUSTOM_TILING_DATA_H_
#define ERF_CUSTOM_TILING_DATA_H_
struct ErfCustomTilingData {
    uint32_t smallCoreDataNum;   // 8 B
    uint32_t bigCoreDataNum;     // 8 B
    uint32_t finalSmallTileNum;  // 4 B
    uint32_t finalBigTileNum;    // 4 B
    uint16_t tileDataNum;        // 2 B
    uint16_t smallTailDataNum;   // 2 B
    uint16_t bigTailDataNum;     // 2 B
    uint8_t  tailBlockNum;       // 1 B
};     
#endif