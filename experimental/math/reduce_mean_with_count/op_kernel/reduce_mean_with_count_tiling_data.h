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



static constexpr int VECTOR_SIZE_W = 32;
static constexpr int VECTOR_OP_MASK_LENGTH = 128;

static constexpr int CACHE_LINE_SIZE = 64;
static constexpr double LAMBDA_1 = 1.0; //性能超参数，搜索确定
static constexpr double LAMBDA_2 = 1.0; //性能超参数，搜索确定



#include "reduce_mean_with_count_address.h"

struct ReduceMeanWithCountTilingData {
    AQAxis A_QAxis;
    QAxis R_QAxis;

    // 完整小块、不完整小块
    int sf[2];
    int sf_AlignedToVectorW;
    int sfa[2];
    int sfa_AlignedToVectorW;

    int32_t f;

    int32_t e, s, es;

    uint64_t mask[SMALL_BLOCK_A_COORDS_UPPER][4];

    bool isAIncomplete;
    bool isRIncomplete;

    uint64_t N_r, N_a;
    uint64_t n_r, n_a;
    int64_t ylen;
    int method;
};
#endif
