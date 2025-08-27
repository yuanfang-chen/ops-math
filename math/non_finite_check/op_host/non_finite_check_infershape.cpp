/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file non_finite_check.cc
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
const int64_t OUTPUT_IDX = 0;

static ge::graphStatus InferShapeForNonFiniteCheck(gert::InferShapeContext* context)
{
    auto out_shape = context->GetOutputShape(OUTPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    out_shape->SetDimNum(1);
    out_shape->SetDim(0, 1);
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataTypeForNonFiniteCheck(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataTypeForNonFiniteCheck");
    context->SetOutputDataType(OUTPUT_IDX, ge::DT_FLOAT);
    OP_LOGD(context, "End to do InferDataTypeForNonFiniteCheck");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(NonFiniteCheck)
    .InferShape(InferShapeForNonFiniteCheck)
    .InferDataType(InferDataTypeForNonFiniteCheck);
} // namespace ops
