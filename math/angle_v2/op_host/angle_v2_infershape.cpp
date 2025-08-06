/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file angle_v2_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr int64_t X_IDX = 0;
static constexpr int64_t Y_IDX = 0;

static ge::graphStatus AngleV2InferShapeFunc(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do AngleV2InferShapeFunc");
    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *xShape;
    OP_LOGD(context, "End to do AngleV2InferShapeFunc");
    return ge::GRAPH_SUCCESS;
}

static graphStatus AngleV2InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do AngleV2InferDataTypeFunc");

    auto inputDtype = context->GetInputDataType(X_IDX);
    OP_LOGD(context, "x dtype: %s", Ops::Base::ToString(inputDtype).c_str());

    if (inputDtype == ge::DT_FLOAT16) {
        context->SetOutputDataType(Y_IDX, inputDtype);
    } else {
        context->SetOutputDataType(Y_IDX, ge::DT_FLOAT);
    }
    auto outputDataType = context->GetOutputDataType(Y_IDX);
    OP_LOGD(context, "y dtype: %s", Ops::Base::ToString(outputDataType).c_str());
    OP_LOGD(context, "End to do AngleV2InferDataTypeFunc end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AngleV2).InferShape(AngleV2InferShapeFunc).InferDataType(AngleV2InferDataTypeFunc);
} // namespace ops
