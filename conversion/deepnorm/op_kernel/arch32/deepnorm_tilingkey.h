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
 * \file deepnorm_tilingkey.h
 * \brief deepnorm tiling key declare
 */

#ifndef __DEEPNORM_TILINGKEY_H__
#define __DEEPNORM_TILINGKEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

// Phase 1: 使用最简单的 AR-全载模板
#define DEEPNORM_TPL_MODE_AR_FULLLOAD 0

ASCENDC_TPL_ARGS_DECL(
    Deepnorm,
    ASCENDC_TPL_UINT_DECL(TEMPLATE_MODE, 1, ASCENDC_TPL_UI_LIST, DEEPNORM_TPL_MODE_AR_FULLLOAD));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(TEMPLATE_MODE, ASCENDC_TPL_UI_LIST, DEEPNORM_TPL_MODE_AR_FULLLOAD)));

#endif
