/**

Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
/*!

\file GROUPED_BIAS_ADD_grad_tiling_key.h
\brief repeat interleave grad tiling key
*/
#ifndef GROUPED_BIAS_ADD_GRAD_TILING_KEY_H
#define GROUPED_BIAS_ADD_GRAD_TILING_KEY_H

#include "atvoss/reduce/reduce_tiling_key_decl.h"

#define GROUPED_BIAS_ADD_GRAD_BIT_WIDTH 4

struct GroupedBiasAddGradTilingKey {
Ops::Base::ReduceTilingKey ReduceTiling;
uint32_t templateNum;
};

ASCENDC_TPL_ARGS_DECL(
, REDUCE_TPL_KEY_DECL(),
ASCENDC_TPL_UINT_DECL(TemplateNum, GROUPED_BIAS_ADD_GRAD_BIT_WIDTH, ASCENDC_TPL_UI_RANGE, 1, 0, 3));

ASCENDC_TPL_SEL(
// ARA
ASCENDC_TPL_ARGS_SEL(
REDUCE_TPL_KEY_SEL_ARA_NORMAL(),
{
ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, ARA_PATTERN),
ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, A1R0, A2R0),
ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_RANGE, 1, C0, C1)
}
ASCENDC_TPL_UINT_SEL(TemplateNum, ASCENDC_TPL_UI_RANGE, 1, 0, 3)),
ASCENDC_TPL_ARGS_SEL(
REDUCE_TPL_KEY_SEL_ARA_GROUP(),
ASCENDC_TPL_UINT_DECL(TemplateNum, GROUPED_BIAS_ADD_GRAD_BIT_WIDTH, ASCENDC_TPL_UI_RANGE, 1, 0, 3)),
);

#endif