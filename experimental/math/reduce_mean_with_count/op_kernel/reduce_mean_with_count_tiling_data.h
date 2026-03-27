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


#include "reduce_mean_with_count_address.h"

struct ReduceMeanWithCountTilingData {
    AQAxis A_QAxis;
    QAxis R_QAxis;

    // 完整小块、不完整小块
    int sf[2];
    int sf_AlignedToVectorW;
    int sfa[2];
    int sfa_AlignedToVectorW;
    int sfr;
    int sfr_AlignedToVectorW;

    int32_t f;

    int32_t e, s, es;

    uint64_t maskR[4];
    uint64_t maskA[4];

    bool isAIncomplete;
    bool isRIncomplete;

    int64_t N_r, N_a;
    int64_t sn_r, sn_a;
    int64_t smallTileLen;
    int64_t bigCores;
    int64_t ylen;
    int method;
};
#endif
