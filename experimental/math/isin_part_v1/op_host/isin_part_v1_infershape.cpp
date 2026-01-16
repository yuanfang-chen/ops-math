/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Liu Jun <@kbryantttt>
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
 * \file isin_part_v1_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeIsinPartV1(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeIsinPartV1");

    // get input shapes
    int64_t elementsNum = 0;
    auto attrs = context->GetAttrs();
    if (attrs) {
        const int64_t* elementsNumAttr = attrs->GetInt(0);
        if (elementsNumAttr) {
            elementsNum = static_cast<int64_t>(*elementsNumAttr);
        }
    }
    gert::Shape outputShape({elementsNum});

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 填充输出shape大小
    *yShape = outputShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeIsinPartV1");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(IsinPartV1).InferShape(InferShapeIsinPartV1);
} // namespace ops