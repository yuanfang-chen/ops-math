/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file neg_struct.h
 * \brief neg_struct
 */
#ifndef NEG_STRUCT_H_
#define NEG_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

namespace NegOp {
#define NEG_TPL_FP16 1
#define NEG_TPL_BF16 2
#define NEG_TPL_FP32 3
#define NEG_TPL_INT8 4
#define NEG_TPL_INT32 5
#define NEG_TPL_INT64 6

#define NEG_TPL_SCH_MODE_0 0
#define NEG_TPL_SCH_MODE_1 1

ASCENDC_TPL_ARGS_DECL(
    Neg, ASCENDC_TPL_UINT_DECL(scheMode, 1, ASCENDC_TPL_UI_LIST, NEG_TPL_SCH_MODE_0, NEG_TPL_SCH_MODE_1),
    ASCENDC_TPL_DTYPE_DECL(
        dType, NEG_TPL_FP16, NEG_TPL_BF16, NEG_TPL_FP32, NEG_TPL_INT8, NEG_TPL_INT32, NEG_TPL_INT64));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(
    ASCENDC_TPL_UINT_SEL(scheMode, ASCENDC_TPL_UI_LIST, NEG_TPL_SCH_MODE_0, NEG_TPL_SCH_MODE_1),
    ASCENDC_TPL_DTYPE_SEL(
        dType, NEG_TPL_FP16, NEG_TPL_BF16, NEG_TPL_FP32, NEG_TPL_INT8, NEG_TPL_INT32, NEG_TPL_INT64)));

#endif // NEG_STRUCT_H_
}
