/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MY_RMS_NORM_STRUCT_H
#define MY_RMS_NORM_STRUCT_H

#include "ascendc/host_api/tiling/template_argument.h"

namespace MyRmsNormNs {

#define MY_RMS_NORM_TPL_FP16 20
#define MY_RMS_NORM_TPL_FP32 30
#define MY_RMS_NORM_TPL_BF16 25

ASCENDC_TPL_ARGS_DECL(MyRmsNorm,
    ASCENDC_TPL_DTYPE_DECL(D_T_X, MY_RMS_NORM_TPL_FP16, MY_RMS_NORM_TPL_FP32, MY_RMS_NORM_TPL_BF16),
    ASCENDC_TPL_DTYPE_DECL(D_T_WEIGHT, MY_RMS_NORM_TPL_FP16, MY_RMS_NORM_TPL_FP32, MY_RMS_NORM_TPL_BF16),
    ASCENDC_TPL_DTYPE_DECL(D_T_Y, MY_RMS_NORM_TPL_FP16, MY_RMS_NORM_TPL_FP32, MY_RMS_NORM_TPL_BF16),
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(D_T_X, MY_RMS_NORM_TPL_FP16),
        ASCENDC_TPL_DTYPE_SEL(D_T_WEIGHT, MY_RMS_NORM_TPL_FP16),
        ASCENDC_TPL_DTYPE_SEL(D_T_Y, MY_RMS_NORM_TPL_FP16),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(D_T_X, MY_RMS_NORM_TPL_FP32),
        ASCENDC_TPL_DTYPE_SEL(D_T_WEIGHT, MY_RMS_NORM_TPL_FP32),
        ASCENDC_TPL_DTYPE_SEL(D_T_Y, MY_RMS_NORM_TPL_FP32),
    ),
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(D_T_X, MY_RMS_NORM_TPL_BF16),
        ASCENDC_TPL_DTYPE_SEL(D_T_WEIGHT, MY_RMS_NORM_TPL_BF16),
        ASCENDC_TPL_DTYPE_SEL(D_T_Y, MY_RMS_NORM_TPL_BF16),
    )
);

struct MyRmsNormTilingData {
    uint64_t totalLength;
    uint64_t batchSize;
    uint64_t hiddenSize;
    uint64_t tileSize;
    uint64_t tileNum;
    float epsilon;
    float invHiddenSize;
    uint32_t usedCoreNum;
    uint32_t rowsPerCore;
    uint32_t rowsTailCore;
    uint32_t schMode;  // 0: normal, 1: H-axis split
};

}

#endif
