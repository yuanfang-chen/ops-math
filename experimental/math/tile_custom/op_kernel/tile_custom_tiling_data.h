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
 * \file tile_custom_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __TILE_CUSTOM_TILLING_DATA_H__
#define __TILE_CUSTOM_TILLING_DATA_H__

struct TileCustomTilingData {
    int64_t totalIn;
    int64_t totalOut;
    int64_t tileNum;

    int64_t n;
    int64_t c;
    int64_t h;
    int64_t w;

    int64_t mN;
    int64_t mC;
    int64_t mH;
    int64_t mW;
};
#endif
