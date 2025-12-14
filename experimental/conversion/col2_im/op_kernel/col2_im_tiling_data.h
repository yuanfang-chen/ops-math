/**
 * This program is free software you can redistribute it and/or modify it.
 * Copyright (c 2025 Huawei Technologies Co. Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License".
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS WITHOUT WARRANTIES OF ANY KIND EITHER EXPRESS OR IMPLIED INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file col2_im_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __COL_2_IM_TILLING_DATA_H__
#define __COL_2_IM_TILLING_DATA_H__

constexpr int32_t MAX_USE_CORE_NUM = 32;  // 设置合理的最大核数

struct Col2ImTilingData {
    // 基础维度参数
    int32_t N;
    int32_t C;
    int32_t H;
    int32_t W;
    
    // 卷积参数
    int32_t kernel_h;
    int32_t kernel_w;
    int32_t stride_val;
    int32_t padding_val;
    int32_t dilation_val;
    
    // 输入列格式维度
    int32_t input_channels; // C * kH * kW
    int32_t L; // out_H * out_W
    int32_t out_H;
    int32_t out_W;
    
    // 元素数量
    uint64_t input_elements;  // 输入col元素总数
    uint64_t output_elements; // 输出图像元素总数
    
    // 核间划分信息（按输出像素划分）
    uint32_t total_output_pixels; // N*C*H*W
    int32_t core_pixel_start[MAX_USE_CORE_NUM];
    int32_t core_pixel_count[MAX_USE_CORE_NUM];
    
    // 核内划分信息
    int32_t tile_pixel_num;
    int32_t core_loop_times[MAX_USE_CORE_NUM];
    int32_t core_tail_pixels[MAX_USE_CORE_NUM];
};
#endif
