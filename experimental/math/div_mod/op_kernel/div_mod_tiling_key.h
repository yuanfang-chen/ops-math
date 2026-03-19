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
 * \file div_mod_tiling_key.h
 * \brief div_mod tiling key declare
 */

/*
 * 目的：定义 FP32/FP16 的 tiling-key。
 * 原因：让 Host 侧 tiling 选择不同 Kernel 专用路径。
 * 时间：2026-01-23。
 */

#ifndef DIV_MOD_TILING_KEY_H
#define DIV_MOD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define DIV_MOD_TPL_SCH_MODE_FP32 0
#define DIV_MOD_TPL_SCH_MODE_FP16 1

ASCENDC_TPL_ARGS_DECL(
    DivMod,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, DIV_MOD_TPL_SCH_MODE_FP32, DIV_MOD_TPL_SCH_MODE_FP16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, DIV_MOD_TPL_SCH_MODE_FP32, DIV_MOD_TPL_SCH_MODE_FP16)));

#endif
