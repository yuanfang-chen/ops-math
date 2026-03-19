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
 * \file reduce_mean_with_count_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_TILLING_DATA_H__
#define __REDUCE_MEAN_WITH_COUNT_TILLING_DATA_H__

#include <cstdint>

static constexpr int64_t MAX_DIM_SIZE = 8;
static constexpr int64_t HALF_MAX_DIM_SIZE = (MAX_DIM_SIZE+1)/2;


static constexpr int32_t LOCAL_TENSOR_SIZE = 51200; //50KiB，最低占用 4/32 ~6.25KiB

static constexpr int SIZE_OF_HALF = 2;

// 小块大小范围
static constexpr int SMALL_BLOCK_SIZE_LOWER = 256;
static constexpr int SMALL_BLOCK_SIZE_UPPER = 512;
static constexpr int SMALL_BLOCK_LEN_UPPER = SMALL_BLOCK_SIZE_UPPER/SIZE_OF_HALF;

static constexpr int VECTOR_SIZE_W = 32;
static constexpr int VECTOR_OP_MASK_LENGTH = 128;
static constexpr int SMALL_BLOCK_MASK_LENGTH = VECTOR_OP_MASK_LENGTH*2;
static constexpr int CACHE_LINE_SIZE = 64;
static constexpr double LAMBDA_1 = 1.0; //性能超参数，搜索确定
static constexpr double LAMBDA_2 = 1.0; //性能超参数，搜索确定


// 每个小块中A轴坐标数量上限
static constexpr int SMALL_BLOCK_A_COORDS_UPPER = SMALL_BLOCK_SIZE_UPPER/SIZE_OF_HALF;

struct DimCoordInfo {
    int64_t dimCount;
    int64_t stride[HALF_MAX_DIM_SIZE];
    int64_t len[HALF_MAX_DIM_SIZE];
    int64_t step0;
};


struct ReduceMeanWithCountTilingData {

    // 小块坐标信息
    // 切分连续的一段内存，便于DataCopy使用
    // 切分轴步长
    // 例如切分A[...][d][e][f][g][...]中e这一维，得到d * ceil(e/s) 个 A'[s][f][g][...]，
    //      (A[i*s:(i+1)*s,:,...])
    // 最后一个A'可能不完整，形状如A'[e%s][f][g][...]
    int64_t smallBlockMaxDimStep;
    uint64_t smallBlockMaxDimStride;
    uint64_t smallBlockMaxDimLen;

    // 小块大小在VECTOR_MASK_LENGTH～VECTOR_MASK_LENGTH*2之间
    int64_t smallBlockLen;


    // 处理小块归约时，每个块内A坐标对应的归约求和mask
    uint64_t lenForACoords;
    uint64_t mask[SMALL_BLOCK_A_COORDS_UPPER][2][2];



    // 大块坐标信息
    DimCoordInfo bigBlockRCoordInfo;
    DimCoordInfo bigBlockACoordInfo;
    
    // 在UB中存储切分轴左边多少个R坐标，多少个A坐标
    int64_t N_r, N_a;

    int64_t tileLenR, tileLenA;

};
#endif
