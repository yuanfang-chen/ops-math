/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mirror_pad_tiling_key.h
 * \brief mirror_pad tiling key declare
 */

#ifndef __MIRROR_PAD_TILING_KEY_H__
#define __MIRROR_PAD_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define MIRROR_PAD_TPL_BF16    27     // bfloat16 
#define MIRROR_PAD_TPL_FP16    1      // float16
#define MIRROR_PAD_TPL_FP32    0      // float32
#define MIRROR_PAD_TPL_FP64    11     // float64
#define MIRROR_PAD_TPL_INT8    2      // int8 
#define MIRROR_PAD_TPL_INT16   6      // int16
#define MIRROR_PAD_TPL_INT32   3      // int32
#define MIRROR_PAD_TPL_INT64   9      // int64 
#define MIRROR_PAD_TPL_UINT8   4      // uint8 
#define MIRROR_PAD_TPL_UINT16  7      // uint16
#define MIRROR_PAD_TPL_UINT32  8      // uint32 
#define MIRROR_PAD_TPL_UINT64  10     // uint64 

ASCENDC_TPL_ARGS_DECL(
    MirrorPad, 
    ASCENDC_TPL_DTYPE_DECL(
        TYPE_X,  
        MIRROR_PAD_TPL_BF16,
        MIRROR_PAD_TPL_UINT8,
        MIRROR_PAD_TPL_FP16,
        MIRROR_PAD_TPL_FP32,
        MIRROR_PAD_TPL_INT8,
        MIRROR_PAD_TPL_INT16,
        MIRROR_PAD_TPL_INT32,
        MIRROR_PAD_TPL_FP64,
        MIRROR_PAD_TPL_UINT16,
        MIRROR_PAD_TPL_UINT32,
        MIRROR_PAD_TPL_UINT64,
        MIRROR_PAD_TPL_INT64
    )
);

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_DTYPE_SEL(
            TYPE_X,
            MIRROR_PAD_TPL_BF16,
            MIRROR_PAD_TPL_UINT8,
            MIRROR_PAD_TPL_FP16,
            MIRROR_PAD_TPL_FP32,
            MIRROR_PAD_TPL_INT8,
            MIRROR_PAD_TPL_INT16,
            MIRROR_PAD_TPL_INT32,
            MIRROR_PAD_TPL_FP64,
            MIRROR_PAD_TPL_UINT16,
            MIRROR_PAD_TPL_UINT32,
            MIRROR_PAD_TPL_UINT64,
            MIRROR_PAD_TPL_INT64
        )
    )
);

#endif // __MIRROR_PAD_TILING_KEY_H__
