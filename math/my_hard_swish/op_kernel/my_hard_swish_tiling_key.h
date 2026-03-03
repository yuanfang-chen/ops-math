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
 * \file my_hard_swish_tiling_key.h
 * \brief MyHardSwish tiling key definitions
 */

#ifndef __MY_HARD_SWISH_TILING_KEY_H__
#define __MY_HARD_SWISH_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// Tiling mode definitions
#define MY_HARD_SWISH_TPL_SCH_MODE_FP16 0
#define MY_HARD_SWISH_TPL_SCH_MODE_FP32 1

// Template arguments declaration
ASCENDC_TPL_ARGS_DECL(
    MyHardSwish,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, MY_HARD_SWISH_TPL_SCH_MODE_FP16, MY_HARD_SWISH_TPL_SCH_MODE_FP32));

// Template selection
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, MY_HARD_SWISH_TPL_SCH_MODE_FP16, MY_HARD_SWISH_TPL_SCH_MODE_FP32)));

#endif // __MY_HARD_SWISH_TILING_KEY_H__
