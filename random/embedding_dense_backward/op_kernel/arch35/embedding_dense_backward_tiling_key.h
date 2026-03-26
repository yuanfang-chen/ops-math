/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_backward_tiling_key.h
 * \brief embedding_dense_backward tiling key declare
 */

#ifndef EMBEDDING_DENSE_BACKWARD_TILING_KEY_H
#define EMBEDDING_DENSE_BACKWARD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP32 0
#define EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP16 1

ASCENDC_TPL_ARGS_DECL(
    EmbeddingDenseBackward,
    ASCENDC_TPL_UINT_DECL(schMode, 1, ASCENDC_TPL_UI_LIST, EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP32, EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP16));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(schMode, ASCENDC_TPL_UI_LIST, EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP32, EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP16)));

#endif // EMBEDDING_DENSE_BACKWARD_TILING_KEY_H
