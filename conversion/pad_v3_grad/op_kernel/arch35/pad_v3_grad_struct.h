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
 * \file pad_v3_grad_struct.h
 * \brief PadV3Grad tiling data struct
 */

#ifndef __PAD_V3_GRAD_STRUCT_H__
#define __PAD_V3_GRAD_STRUCT_H__

#include "ascendc/host_api/tiling/template_argument.h"

constexpr uint32_t PAD_V3_GRAD_MAX_DIMS_NUM = 8;

constexpr uint8_t TPL_MODE_CONSTANT = 0;
constexpr uint8_t TPL_MODE_EDGE = 1;
constexpr uint8_t TPL_MODE_REFLECT = 2;
constexpr uint8_t TPL_MODE_SYMMETRIC = 3;
constexpr uint8_t TPL_MODE_CIRCULAR = 4;

struct PadV3GradACTilingData {
    uint8_t dimNum;
    uint64_t inShape[PAD_V3_GRAD_MAX_DIMS_NUM];
    uint64_t outShape[PAD_V3_GRAD_MAX_DIMS_NUM];
    uint64_t inStride[PAD_V3_GRAD_MAX_DIMS_NUM];
    uint64_t outStride[PAD_V3_GRAD_MAX_DIMS_NUM];
    int64_t leftPad[PAD_V3_GRAD_MAX_DIMS_NUM];
    int64_t rightPad[PAD_V3_GRAD_MAX_DIMS_NUM];
};

struct padV3GradPaddingInfo {
    int64_t padFront[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
    int64_t padBack[PAD_V3_GRAD_MAX_DIMS_NUM] = {0};
};

#endif
