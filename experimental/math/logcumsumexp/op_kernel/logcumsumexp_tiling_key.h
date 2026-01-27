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
 * \file logcumsumexp_tiling_key.h
 * \brief logcumsumexp tiling key declare
 */
#ifndef __LOGCUMSUMEXP_TILING_KEY_H__
#define __LOGCUMSUMEXP_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

#define LOGCUMSUMEXP_MODE_CONT 0  // dim is the last dimension (Continuous Case)
#define LOGCUMSUMEXP_MODE_NON_CONT 1  // dim is NOT the last dimension (Non-Continuous Case)

ASCENDC_TPL_ARGS_DECL(
    Logcumsumexp,
    ASCENDC_TPL_UINT_DECL(mode, 1, ASCENDC_TPL_UI_LIST, LOGCUMSUMEXP_MODE_CONT, LOGCUMSUMEXP_MODE_NON_CONT));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(mode, ASCENDC_TPL_UI_LIST, LOGCUMSUMEXP_MODE_CONT, LOGCUMSUMEXP_MODE_NON_CONT)));

#endif
