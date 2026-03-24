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
 * \file reduce_mean_with_count_tiling_key.h
 * \brief reduce_mean_with_count tiling key declare
 */

#ifndef __REDUCE_MEAN_WITH_COUNT_TILING_KEY_H__
#define __REDUCE_MEAN_WITH_COUNT_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// 归约数据是否能全部放入UB
#define REDUCE_ONCE_TRUE 1
#define REDUCE_ONCE_FALSE 0

// 顺序算R剩余K个，然后二叉树归约R
#define REDUCE_MEAN_WITH_COUNT_MEHOD_A 1
#define REDUCE_MEAN_WITH_COUNT_MEHOD_B 2

#define REDUCE_MEAN_WITH_COUNT_FLOAT 0
#define REDUCE_MEAN_WITH_COUNT_HALF 1
#define REDUCE_MEAN_WITH_COUNT_BF 27

#ifndef LOCAL
#include "graph/c_types.h"
#endif

ASCENDC_TPL_ARGS_DECL(
    ReduceMeanWithCount,
    ASCENDC_TPL_DATATYPE_DECL(D_T_X, C_DT_FLOAT16, C_DT_BF16, C_DT_FLOAT, ASCENDC_TPL_INPUT(0)),
    ASCENDC_TPL_UINT_DECL(D_REDUCE_BIG_METHOD, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, REDUCE_MEAN_WITH_COUNT_MEHOD_A, REDUCE_MEAN_WITH_COUNT_MEHOD_B)
);

/* 模板参数组合 */
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT16),
        ASCENDC_TPL_UINT_SEL(D_REDUCE_BIG_METHOD, ASCENDC_TPL_UI_LIST, REDUCE_MEAN_WITH_COUNT_MEHOD_A, REDUCE_MEAN_WITH_COUNT_MEHOD_B)
    ),

    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_BF16),
        ASCENDC_TPL_UINT_SEL(D_REDUCE_BIG_METHOD, ASCENDC_TPL_UI_LIST, REDUCE_MEAN_WITH_COUNT_MEHOD_A, REDUCE_MEAN_WITH_COUNT_MEHOD_B)
    ),

    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
        ASCENDC_TPL_DATATYPE_SEL(D_T_X, C_DT_FLOAT),
        ASCENDC_TPL_UINT_SEL(D_REDUCE_BIG_METHOD, ASCENDC_TPL_UI_LIST, REDUCE_MEAN_WITH_COUNT_MEHOD_A, REDUCE_MEAN_WITH_COUNT_MEHOD_B)
    ),
);

#endif