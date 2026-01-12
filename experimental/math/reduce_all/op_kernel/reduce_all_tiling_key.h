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
 * \file reduce_all_tiling_key.h
 * \brief ReduceAll tiling key declaration
 */

#ifndef __REDUCE_ALL_TILING_KEY_H__
#define __REDUCE_ALL_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/**
 * @brief Tiling Key 定义
 * ReduceAll 只支持 int8 (bool) 类型，因此 tiling key 只有一个值
 */

#define REDUCE_ALL_KEY_INT8   0   // int8 (bool)

ASCENDC_TPL_ARGS_DECL(
    ReduceAll,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST,
        REDUCE_ALL_KEY_INT8));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST,
        REDUCE_ALL_KEY_INT8)));

#endif // __REDUCE_ALL_TILING_KEY_H__
