/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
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
 * \file sign_bits_unpack_infershape.cpp
 * \brief
*/
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeSignBitsUnpack(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSignBitsUnpack");

    const gert::Shape* inputShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    gert::Shape* outputShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    auto inputShapeSize = inputShape->GetDimNum();
    outputShape->SetDimNum(inputShapeSize);
    for (size_t i = 0; i < inputShapeSize; i++) {
        int64_t dim = inputShape->GetDim(i);
        if (i == inputShapeSize - 1) {
            outputShape->SetDim(i, dim * 8);
        } else {
            outputShape->SetDim(i, dim);
        }
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSignBitsUnpack");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SignBitsUnpack).InferShape(InferShapeSignBitsUnpack);
} // namespace ops
