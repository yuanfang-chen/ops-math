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
 * \file matrix_set_diag_infershape.cpp
 * \brief infershape func of MatrixSetDiag
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

ge::graphStatus MatrixSetDiagInferShapeFunc(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    const gert::Shape* d_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, d_shape);
    const gert::Shape* y_shape = context->GetOutShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);

    // check size
    size_t input_dim_num = x_shape->GetDimNum();
    OP_CHECK_IF(
        input_dim_num < 2, OP_LOGE(context->GetNodeName(), "input shape must at least 2 dims."),
        return ge::GRAPH_FAILED);
    size_t d_dim_num = d_shape->GetDimNum();
    OP_CHECK_IF(
        d_dim_num != input_dim_num - 1, OP_LOGE(context->GetNodeName(), "diag dims must input dims-1"),
        return ge::GRAPH_FAILED);

    // check unknown
    if (IsUnknownDim(*x_shape)) {
        if (IsUnknownDim(*d_shape)) {
            OP_LOGE(context->GetNodeName(), "input and diag are both unkown");
            return ge::GRAPH_FAILED;
        } else {
            SetYshapeFromDiag(d_shape, y_shape);
            OP_LOGI(context->GetNodeName(), "set output shape from diagonal");
            return ge::GRAPH_SUCCESS;
        }
    }

    // check relation
    for (size_t i = 0; i < d_dim_num - 1; i++) {
        OP_CHECK_IF(
            x_shape->GetDim(i) != d_shape->GetDim(i), OP_LOGE(context->GetNodeName(), "dim %ld not the smae"),
            return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(
        std::min(x_shape->GetDim(input_dim_num - 1), x_shape->GetDim(input_dim_num - 2)) !=
            d_shape->GetDim(d_dim_num - 1),
        OP_LOGE(context->GetNodeName(), "dim %ld not the smae"), return ge::GRAPH_FAILED);

    // set value
    *y_shape = *x_shape;
    OP_LOGD(context, "y shape: %s", Ops::Base::ToString(*y_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

bool IsUnknownDim(const gert::Shape& shape)
{
    for (size_t i = 0U; i < shape.GetDimNum(); ++i) {
        if (shape.GetDim(i) == ge::UNKNOWN_DIM) {
            return true;
        }
    }
    return false;
}

void SetYshapeFromDiag(const gert::Shape* d_shape, gert::Shape* y_shape)
{
    set_t d_dim_num = d_shape->GetDimNum();
    y_shape->SetDimNum(d_dim_num + 1);
    for (size_t i = 0; i < d_dim_num; i++) {
        y_shape->SetDimNum(i, d_shape->GetDim(i));
    }
    y_shape->AppendDim(d_shape->GetDim(d_dim_num - 1));
}

ge::graphStatus MatrixSetDiagInferDataTypeFunc(gert::InferDataTypeContext* context)
{
    auto inputDtype = context->GetInputDataType(0);
    OP_LOGD(context, "x dtype: %s", Ops::Base::ToString(inputDtype).c_str());
    auto diagDtype = context->GetInputDataType(1);
    OP_CHECK_IF(
        inputDtype != diagDtype, OP_LOGE(context->GetNodeName(), "input and diag datatype are not the smae"),
        return ge::GRAPH_FAILED);

    context->SetOutputDataType(0, inputDtype);
    OP_LOGD(context, "End to do FillDiagonalV2InferDataTypeFunc end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MatrixSetDiag).InferShape(MatrixSetDiagInferShapeFunc).InferDataType(MatrixSetDiagInferDataTypeFunc);
} // namespace ops
