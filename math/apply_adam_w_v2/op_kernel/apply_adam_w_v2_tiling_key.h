/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#ifndef APPLY_ADAM_W_V2_TILING_KEY_H
#define APPLY_ADAM_W_V2_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

// 定义模板参数：数据类型
ASCENDC_TPL_ARGS_DECL(
    apply_adam_w_v2,
    ASCENDC_TPL_DATATYPE_DECL(D_T, 1, (half, bfloat16_t, float))  // 数据类型：FP16, BF16, FP32
);

// 定义模板选择
ASCENDC_TPL_SEL(
    // 模板1: FP32
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, float)
    ),
    // 模板2: FP16
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, half)
    ),
    // 模板3: BF16
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
        ASCENDC_TPL_DATATYPE_SEL(D_T, bfloat16_t)
    )
);

#endif // APPLY_ADAM_W_V2_TILING_KEY_H
