/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Li Zhi <@hitLeechi>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file range_infer.cpp
 * \brief
 */
#include "log/log.h"
#include <cmath>
#include "register/op_impl_registry.h"
#include "register/op_def_registry.h"
#include "graph/utils/type_utils.h"

using namespace ge;
namespace ops {

static ge::graphStatus GetInputVal(const gert::Tensor* tensor, ge::DataType type, float& val)
{
    switch (type) {
        case ge::DT_FLOAT:
            val = *tensor->GetData<float>();
            break;
        case ge::DT_INT64:
            val = static_cast<float>(*tensor->GetData<int64_t>());
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    printf("[InferShape] ENTER\n");
    if (context == nullptr) {
        printf("[InferShape] ERROR: InferShapeContext is null!\n");
        return ge::GRAPH_FAILED;
    }

    auto tensorStart = context->GetInputTensor(0);
    auto tensorEnd = context->GetInputTensor(1);
    auto tensorStep = context->GetInputTensor(2);
    if (tensorStart == nullptr || tensorEnd == nullptr || tensorStep == nullptr) {
        printf("[InferShape] ERROR: One or more input tensors are null!\n");
        return ge::GRAPH_FAILED;
    }

    float startVal = 0.0f, endVal = 0.0f, stepVal = 1.0f;
    if (GetInputVal(tensorStart, context->GetInputDesc(0)->GetDataType(), startVal) != ge::GRAPH_SUCCESS ||
        GetInputVal(tensorEnd, context->GetInputDesc(1)->GetDataType(), endVal) != ge::GRAPH_SUCCESS ||
        GetInputVal(tensorStep, context->GetInputDesc(2)->GetDataType(), stepVal) != ge::GRAPH_SUCCESS) {
        printf("[InferShape] ERROR: Unsupported data type\n");
        return ge::GRAPH_FAILED;
    }

    float diff = std::abs(endVal - startVal);
    float stepAbs = std::abs(stepVal);
    int64_t output_length = static_cast<int64_t>(std::ceil(diff / stepAbs));

    gert::Shape* y_shape = context->GetOutputShape(0);
    if (y_shape == nullptr) {
        printf("[InferShape] ERROR: Output shape is null!\n");
        return ge::GRAPH_FAILED;
    }
    y_shape->SetDimNum(1);
    y_shape->SetDim(0, output_length);

    printf("[InferShape] EXIT\n");
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Range).InputsDataDependency({0, 1, 2}).InferShape(InferShape);
} // namespace ops
