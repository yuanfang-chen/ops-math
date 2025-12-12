/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Li Zhi<@hitLeechi>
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
 * \file reduce_prod_v2_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeReduceProdV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeReduceProdV2");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    // *yShape = *xShape;
    auto attrs = context->GetAttrs();
    int32_t axes = 0;  // 默认值
    int32_t keepdims = 1;
    if(attrs) {
        if (attrs->GetInt(0)) {
            axes = *(attrs->GetInt(0));
        }
        if (attrs->GetInt(1)) {
            keepdims = *(attrs->GetInt(1));
        }
    }
    auto xShapeSize = xShape->GetDimNum();
    if(keepdims == 1) {
        yShape->SetDimNum(xShapeSize);
        yShape->SetDim(axes, 1);
        if(axes == 0) yShape->SetDim(1, xShape->GetDim(1));
        else yShape->SetDim(0,xShape->GetDim(0));
    }else{
        yShape->SetDimNum(1);
        if(axes == 0) yShape->SetDim(0, xShape->GetDim(1));
        else yShape->SetDim(0,xShape->GetDim(0));
    }
    OP_LOGD(context->GetNodeName(), "End to do InferShapeReduceProdV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReduceProdV2).InferShape(InferShapeReduceProdV2);
} // namespace ops