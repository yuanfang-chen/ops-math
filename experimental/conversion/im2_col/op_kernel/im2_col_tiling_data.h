/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Qiu Zhuang <@qiu-zhuang>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file im2_col_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _ROTARY_POSITION_EMBEDDING_GRAD_TILING_DATA_H_
#define _ROTARY_POSITION_EMBEDDING_GRAD_TILING_DATA_H_

constexpr int32_t MAX_USE_CORE_NUM = 32;  // 设置合理的最大核数

struct Im2ColTilingData {
    // 基础计算参数
    int32_t N;
    int32_t C;
    int32_t H;
    int32_t W;
    int32_t kernel_h;
    int32_t kernel_w;
    int32_t stride_val;
    int32_t padding_val;
    int32_t out_H;
    int32_t out_W;
    int32_t L;
    int32_t output_channels;

    // 核间划分
    uint64_t input_elements;
    uint32_t total_output_elements;
    int32_t core_element_start[MAX_USE_CORE_NUM];
    int32_t core_element_count[MAX_USE_CORE_NUM];

    // 核内划分（tile）
    int32_t tile_element_num;
    int32_t core_loop_times[MAX_USE_CORE_NUM];
    int32_t core_tail_elements[MAX_USE_CORE_NUM];
};
#endif