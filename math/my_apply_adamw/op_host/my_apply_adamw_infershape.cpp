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
 * \file my_apply_adamw_infershape.cpp
 * \brief AdamW 优化器 Shape 推导
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShapeMyApplyAdamw(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeMyApplyAdamw");

    // 获取输入 shape（所有输入 shape 相同）
    const gert::Shape* varShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    // 获取 3 个输出 shape
    gert::Shape* varOutShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    
    gert::Shape* expAvgOutShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, expAvgOutShape);
    
    gert::Shape* expAvgSqOutShape = context->GetOutputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, expAvgSqOutShape);

    // 填充输出 shape（与输入 shape 相同）
    auto varShapeSize = varShape->GetDimNum();
    
    // var_out
    varOutShape->SetDimNum(varShapeSize);
    for (size_t i = 0; i < varShapeSize; i++) {
        varOutShape->SetDim(i, varShape->GetDim(i));
    }
    
    // exp_avg_out
    expAvgOutShape->SetDimNum(varShapeSize);
    for (size_t i = 0; i < varShapeSize; i++) {
        expAvgOutShape->SetDim(i, varShape->GetDim(i));
    }
    
    // exp_avg_sq_out
    expAvgSqOutShape->SetDimNum(varShapeSize);
    for (size_t i = 0; i < varShapeSize; i++) {
        expAvgSqOutShape->SetDim(i, varShape->GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeMyApplyAdamw");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MyApplyAdamw).InferShape(InferShapeMyApplyAdamw);
} // namespace ops