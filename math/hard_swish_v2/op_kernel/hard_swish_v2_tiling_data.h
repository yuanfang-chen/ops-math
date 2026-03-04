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
 * \file hard_swish_v2_tiling_data.h
 * \brief HardSwishV2 Tiling数据结构定义
 */
#ifndef HARD_SWISH_V2_TILING_DATA_H
#define HARD_SWISH_V2_TILING_DATA_H

struct HardSwishV2TilingData {
    int64_t totalLength;       // 总元素个数
    int64_t tileNum;           // 每个核上切分的tile数量
    int64_t tileDataNum;       // 每个tile处理的数据量
    int64_t tailDataNum;       // 尾部tile处理的数据量
    int64_t formerNum;         // 大核数量
    int64_t formerLength;      // 大核处理的数据量
    int64_t tailLength;        // 小核处理的数据量
};

#endif // HARD_SWISH_V2_TILING_DATA_H
