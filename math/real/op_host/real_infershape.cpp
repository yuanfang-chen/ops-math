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
 * \file real_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "infershape_elewise_util.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferDataType4Real(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4Real begin");
    DataType input_x_dtype = context->GetInputDataType(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_x_dtype != DT_UNDEFINED);

    DataType output_dtype = input_x_dtype;
    if (input_x_dtype == DT_COMPLEX64) {
        output_dtype = DT_FLOAT;
    } else if (input_x_dtype == DT_COMPLEX32) {
        output_dtype = DT_FLOAT16;
    } else if (input_x_dtype == DT_COMPLEX128) {
        output_dtype = DT_DOUBLE;
    }

    context->SetOutputDataType(0, output_dtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4Real end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Real).InferShape(InferShape4Elewise).InferDataType(InferDataType4Real);
} // namespace ops
