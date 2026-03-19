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
 * \file div_mod_tiling_data.h
 * \brief DivMod 算子的 Host -> Kernel Tiling 数据结构。
 *
 * 由 Host 侧 div_mod_tiling.cpp 填充，传递给 Kernel 侧 div_mod.h 使用。
 * 描述了多核分片信息：哪些 core 分到较多元素（former），哪些分到较少（tail）。
 */

#ifndef DIV_MOD_TILING_DATA_H
#define DIV_MOD_TILING_DATA_H

struct DivModTilingData {
    uint32_t formerNum = 0;      // 分到较多元素的 core 数量
    uint32_t tailNum = 0;        // 分到较少元素的 core 数量
    uint32_t formerLength = 0;   // former core 每个分到的对齐元素数
    uint32_t tailLength = 0;     // tail core 每个分到的对齐元素数
    uint32_t alignNum = 0;       // 对齐粒度（32B / sizeof(T)）
    uint32_t totalLength = 0;    // 输出总元素数（未对齐的真实值）

    int64_t tileNum = 0;         // 预留：每个 core 内的 tile 数（Kernel 侧自行计算）
};

#endif
