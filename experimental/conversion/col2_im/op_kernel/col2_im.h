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
 * \file col2_im.h
 * \brief
 */
#ifndef COL_2_IM_H
#define COL_2_IM_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "col2_im_tiling_data.h"
#include "col2_im_tiling_key.h"

namespace NsCol2Im {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class Col2Im {
public:
    __aicore__ inline Col2Im(){};

    __aicore__ inline void Init(GM_ADDR col, GM_ADDR x, const Col2ImTilingData &tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyOut(int32_t progress, int32_t current_tile_size);
    __aicore__ inline void Compute(int32_t progress, int32_t current_tile_size);
    __aicore__ inline void PixelIndexToNCHW(int32_t pixelIdx, int32_t& n, int32_t& c, int32_t& h, int32_t& w);
    __aicore__ inline bool CalculateOutputPosition(int32_t h, int32_t w, int32_t kh, int32_t kw, 
                                                     int32_t& h_out, int32_t& w_out);
    __aicore__ inline int32_t CalculateColIndex(int32_t n, int32_t c, int32_t kh, int32_t kw, 
                                                  int32_t h_out, int32_t w_out);

private:
    TPipe pipe;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueX;
    TBuf<QuePosition::VECCALC> accumBuffer;
    TBuf<QuePosition::VECCALC> tempBuffer;

    GlobalTensor<T> colGm;
    GlobalTensor<T> xGm;

    int32_t core_id;
    int32_t aligned_tile_size;

    Col2ImTilingData tiling;
};

template <typename T>
__aicore__ inline void Col2Im<T>::Init(GM_ADDR col, GM_ADDR x, const Col2ImTilingData &tilingData)
{
    this->tiling = tilingData;

    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    this->core_id = AscendC::GetBlockIdx();
        
    if (tiling.core_pixel_count[this->core_id] <= 0) {
        return;
    }

    colGm.SetGlobalBuffer((__gm__ T *)col, tiling.input_elements);
    xGm.SetGlobalBuffer((__gm__ T *)x, tiling.output_elements);
        
    uint32_t elements_per_block = 32 / sizeof(T);
    this->aligned_tile_size = ((tiling.tile_pixel_num + elements_per_block - 1) / elements_per_block) * elements_per_block;
        
    // 初始化缓冲区
    pipe.InitBuffer(outQueueX, BUFFER_NUM, this->aligned_tile_size * sizeof(T));
    pipe.InitBuffer(accumBuffer, this->aligned_tile_size * sizeof(T));
    pipe.InitBuffer(tempBuffer, this->aligned_tile_size * sizeof(T));
}


template <typename T>
__aicore__ inline void Col2Im<T>::PixelIndexToNCHW(int32_t pixelIdx, int32_t& n, int32_t& c, int32_t& h, int32_t& w)
{
    int32_t HW = tiling.H * tiling.W;
    int32_t CHW = tiling.C * HW;
    
    n = pixelIdx / CHW;
    int32_t remaining = pixelIdx % CHW;
    c = remaining / HW;
    remaining = remaining % HW;
    h = remaining / tiling.W;
    w = remaining % tiling.W;
}

template <typename T>
__aicore__ inline bool Col2Im<T>::CalculateOutputPosition(int32_t h, int32_t w, int32_t kh, int32_t kw, 
                                                     int32_t& h_out, int32_t& w_out)
{
    int32_t kh_dilated = kh * tiling.dilation_val;
    int32_t kw_dilated = kw * tiling.dilation_val;
    
    int32_t h_numerator = h + tiling.padding_val - kh_dilated;
    int32_t w_numerator = w + tiling.padding_val - kw_dilated;
    
    if (h_numerator % tiling.stride_val != 0 || w_numerator % tiling.stride_val != 0) {
        return false;
    }
        
    h_out = h_numerator / tiling.stride_val;
    w_out = w_numerator / tiling.stride_val;
    
    if (h_out < 0 || h_out >= tiling.out_H || w_out < 0 || w_out >= tiling.out_W) {
        return false;
    }
    
    return true;
}

template <typename T>
__aicore__ inline int32_t Col2Im<T>::CalculateColIndex(int32_t n, int32_t c, int32_t kh, int32_t kw, 
                                                  int32_t h_out, int32_t w_out)
{
    int32_t channel_block = c * (tiling.kernel_h * tiling.kernel_w) + kh * tiling.kernel_w + kw;
    int32_t pos_idx = h_out * tiling.out_W + w_out;
    int32_t colIdx = n * (tiling.input_channels * tiling.L) + channel_block * tiling.L + pos_idx;
    
    return colIdx;
}

template <typename T>
__aicore__ inline void Col2Im<T>::CopyOut(int32_t progress, int32_t current_tile_size)
{
    AscendC::LocalTensor<T> xLocal = outQueueX.DeQue<T>();
        
    int32_t pixelOffset = tiling.core_pixel_start[this->core_id] + progress * tiling.tile_pixel_num;
        
    if (current_tile_size > 0) {
        uint32_t bytes_to_copy = current_tile_size * sizeof(T);
    
        if (bytes_to_copy % 32 == 0) {
            AscendC::DataCopy(xGm[pixelOffset], xLocal, current_tile_size);
        } else {
            AscendC::DataCopyExtParams copyParams{
                1,
                bytes_to_copy,
                0,
                0,
                0
            };
            
            AscendC::DataCopyPad(xGm[pixelOffset], xLocal, copyParams);
        }
    }
    
    outQueueX.FreeTensor(xLocal);
}

template <typename T>
__aicore__ inline void Col2Im<T>::Compute(int32_t progress, int32_t current_tile_size)
{
    AscendC::LocalTensor<T> xLocal = outQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> accumLocal = accumBuffer.Get<T>();
    AscendC::LocalTensor<T> tempLocal = tempBuffer.Get<T>();
        
    // 初始化累加器为0
    T zero_val = static_cast<T>(0);
    AscendC::Duplicate(accumLocal, zero_val, this->aligned_tile_size);
        
    int32_t pixelStart = tiling.core_pixel_start[this->core_id] + progress * tiling.tile_pixel_num;
        
    // 遍历所有kernel位置进行批量累加
    for (int32_t kh = 0; kh < tiling.kernel_h; kh++) {
        for (int32_t kw = 0; kw < tiling.kernel_w; kw++) {
            // 初始化临时buffer
            AscendC::Duplicate(tempLocal, zero_val, this->aligned_tile_size);

            // 批量收集当前kernel位置对所有像素的贡献
            for (int32_t i = 0; i < current_tile_size; i++) {
                int32_t pixelIdx = pixelStart + i;
                
                if (pixelIdx >= tiling.total_output_pixels) {
                    continue;
                }
                
                // 解析像素坐标
                int32_t n, c, h, w;
                PixelIndexToNCHW(pixelIdx, n, c, h, w);
                
                // 检查该kernel位置是否对当前像素有贡献
                int32_t h_out, w_out;
                if (!CalculateOutputPosition(h, w, kh, kw, h_out, w_out)) {
                    continue;
                }
                
                // 计算col索引
                int32_t colIdx = CalculateColIndex(n, c, kh, kw, h_out, w_out);
                
                if (colIdx >= 0 && colIdx < tiling.input_elements) {
                    T value = colGm.GetValue(colIdx);
                    tempLocal.SetValue(i, static_cast<T>(value));
                }
            }
            
            // 批量累加：accumLocal += tempLocal
            AscendC::Add(accumLocal, accumLocal, tempLocal, this->aligned_tile_size);
        }
    }
        
    // 复制结果
    AscendC::DataCopy(xLocal, accumLocal, this->aligned_tile_size);
    
    outQueueX.EnQue<T>(xLocal);
}

template <typename T>
__aicore__ inline void Col2Im<T>::Process()
{
    int32_t loopCount = tiling.core_loop_times[this->core_id];
        
    for (int32_t i = 0; i < loopCount; i++) 
    {
        int32_t current_tile_size;
        if (i == loopCount - 1) {
            current_tile_size = tiling.core_tail_pixels[this->core_id];
        } else {
            current_tile_size = tiling.tile_pixel_num;
        }
            
        Compute(i, current_tile_size);
        CopyOut(i, current_tile_size);
    }
}

} // namespace NsCol2Im
#endif // COL_2_IM_H