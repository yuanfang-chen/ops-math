/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file my_apply_adam_w_infershape.cpp
 * @brief Shape inference for my_apply_adam_w operator
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;
static constexpr int64_t IDX_3 = 3;

/**
 * @brief InferShape for MyApplyAdamW
 * @note Inputs: var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power
 *       Outputs: var, m, v (in-place updates)
 */
static ge::graphStatus InferShape4MyApplyAdamW(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4MyApplyAdamW");

    // Get input shapes - var, m, v, grad should have the same shape
    const gert::Shape* varShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    const gert::Shape* gradShape = context->GetInputShape(IDX_3);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    // Output shapes are the same as input shapes (in-place operation)
    // Output 0: var
    gert::Shape* varOutShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    varOutShape->SetDimNum(varShape->GetDimNum());
    for (size_t i = 0; i < static_cast<size_t>(varShape->GetDimNum()); i++) {
        varOutShape->SetDim(i, varShape->GetDim(i));
    }

    // Output 1: m
    gert::Shape* mOutShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);
    mOutShape->SetDimNum(varShape->GetDimNum());
    for (size_t i = 0; i < static_cast<size_t>(varShape->GetDimNum()); i++) {
        mOutShape->SetDim(i, varShape->GetDim(i));
    }

    // Output 2: v
    gert::Shape* vOutShape = context->GetOutputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, vOutShape);
    vOutShape->SetDimNum(varShape->GetDimNum());
    for (size_t i = 0; i < static_cast<size_t>(varShape->GetDimNum()); i++) {
        vOutShape->SetDim(i, varShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4MyApplyAdamW");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MyApplyAdamW).InferShape(InferShape4MyApplyAdamW);
} // namespace ops
