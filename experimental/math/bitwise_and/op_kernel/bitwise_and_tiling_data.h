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
 * \file bitwise_and_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __BITWISE_AND_TILLING_DATA_H__
#define __BITWISE_AND_TILLING_DATA_H__

struct BitwiseAndTilingData{
    uint64_t smallCoreDataNum;    // 小核心处理的数据量
    uint64_t bigCoreDataNum;      // 大核心处理的数据量
    uint64_t finalBigTileNum;     // 大核心最终分块数
    uint64_t finalSmallTileNum;   // 小核心最终分块数
    uint64_t tileDataNum;         // 单分块数据量
    uint64_t smallTailDataNum;    // 小核心尾部分块数据量
    uint64_t bigTailDataNum;      // 大核心尾部分块数据量
    uint64_t tailBlockNum;        // 尾部分块数
} ;
#endif
