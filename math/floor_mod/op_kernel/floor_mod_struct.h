/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file floor_mod_struct.h
 * \brief
 */

#ifndef FLOOR_MOD_STRUCT_H
#define FLOOR_MOD_STRUCT_H

#include "ascendc/host_api/tiling/template_argument.h"

namespace FloorModNs
{

#define FLOOR_MOD_TPL_BF16 10
#define FLOOR_MOD_TPL_FP16 20
#define FLOOR_MOD_TPL_FP32 30
#define FLOOR_MOD_TPL_INT32 40

    ASCENDC_TPL_ARGS_DECL(
        FloorMod,
        ASCENDC_TPL_DTYPE_DECL(D_T_X1, FLOOR_MOD_TPL_INT32, FLOOR_MOD_TPL_FP16, FLOOR_MOD_TPL_BF16, FLOOR_MOD_TPL_FP32),
        ASCENDC_TPL_DTYPE_DECL(D_T_X2, FLOOR_MOD_TPL_INT32, FLOOR_MOD_TPL_FP16, FLOOR_MOD_TPL_BF16, FLOOR_MOD_TPL_FP32),
        ASCENDC_TPL_DTYPE_DECL(D_T_Y, FLOOR_MOD_TPL_INT32, FLOOR_MOD_TPL_FP16, FLOOR_MOD_TPL_BF16, FLOOR_MOD_TPL_FP32), );

    ASCENDC_TPL_SEL(
        ASCENDC_TPL_ARGS_SEL(
            ASCENDC_TPL_DTYPE_SEL(D_T_X1, FLOOR_MOD_TPL_INT32), ASCENDC_TPL_DTYPE_SEL(D_T_X2, FLOOR_MOD_TPL_INT32),
            ASCENDC_TPL_DTYPE_SEL(D_T_Y, FLOOR_MOD_TPL_INT32), ),
        ASCENDC_TPL_ARGS_SEL(
            ASCENDC_TPL_DTYPE_SEL(D_T_X1, FLOOR_MOD_TPL_FP16), ASCENDC_TPL_DTYPE_SEL(D_T_X2, FLOOR_MOD_TPL_FP16),
            ASCENDC_TPL_DTYPE_SEL(D_T_Y, FLOOR_MOD_TPL_FP16), ),
        ASCENDC_TPL_ARGS_SEL(
            ASCENDC_TPL_DTYPE_SEL(D_T_X1, FLOOR_MOD_TPL_FP32), ASCENDC_TPL_DTYPE_SEL(D_T_X2, FLOOR_MOD_TPL_FP32),
            ASCENDC_TPL_DTYPE_SEL(D_T_Y, FLOOR_MOD_TPL_FP32), ),
        ASCENDC_TPL_ARGS_SEL(
            ASCENDC_TPL_DTYPE_SEL(D_T_X1, FLOOR_MOD_TPL_BF16), ASCENDC_TPL_DTYPE_SEL(D_T_X2, FLOOR_MOD_TPL_BF16),
            ASCENDC_TPL_DTYPE_SEL(D_T_Y, FLOOR_MOD_TPL_BF16), ));

    struct FloorModTilingData
    {
        uint32_t usableUbSize;
        uint32_t needCoreNum;
        uint64_t totalDataCount;
        uint64_t perCoreDataCount;
        uint64_t tailDataCoreNum;
        uint64_t lastCoreDataCount;
    };
} // namespace FloorModNs
#endif // FLOOR_MOD_STRUCT_H