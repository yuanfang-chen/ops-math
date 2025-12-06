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

static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    printf("[InferShape] ENTER\n");

    // 检查context指针是否为空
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

    // 计算Range的输出长度: ceil((end - start) / step)
    float startVal = 0.0f, endVal = 0.0f, stepVal = 1.0f;

    // 根据数据类型获取值
    const auto inputDataType_1 = context->GetInputDesc(0)->GetDataType();
    const auto inputDataType_2 = context->GetInputDesc(1)->GetDataType();
    const auto inputDataType_3 = context->GetInputDesc(2)->GetDataType();

    // 获取start值 - 参考Range的实现，只支持float
    switch (inputDataType_1) {
        case ge::DT_FLOAT:
            startVal = *reinterpret_cast<const float*>(tensorStart);
            break;
        case ge::DT_INT64:
            startVal = static_cast<float>(*reinterpret_cast<const int64_t*>(tensorStart));
            break;
        default:
            printf("[InferShape] ERROR: Unsupported start data type\n");
            return ge::GRAPH_FAILED;
    }

    // 获取end值
    switch (inputDataType_2) {
        case ge::DT_FLOAT:
            endVal = *reinterpret_cast<const float*>(tensorEnd);
            break;
        case ge::DT_INT64:
            endVal = static_cast<float>(*reinterpret_cast<const int64_t*>(tensorEnd));
            break;
        default:
            printf("[InferShape] ERROR: Unsupported end data type\n");
            return ge::GRAPH_FAILED;
    }

    // 获取step值
    switch (inputDataType_3) {
        case ge::DT_FLOAT:
            stepVal = *reinterpret_cast<const float*>(tensorStep);
            break;
        case ge::DT_INT64:
            stepVal = static_cast<float>(*reinterpret_cast<const int64_t*>(tensorStep));
            break;
        default:
            printf("[InferShape] ERROR: Unsupported step data type\n");
            return ge::GRAPH_FAILED;
    }

    // 计算输出长度: ceil(abs(end - start) / abs(step))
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

IMPL_OP_INFERSHAPE(Range).InputsDataDependency({0,1,2}).InferShape(InferShape);
} // namespace ops
