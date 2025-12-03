/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ger_v2_infer.cpp
 * \brief
*/
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t OUT_DIMS = 2;
static constexpr int64_t OUT_DIM_0 = 0U;
static constexpr int64_t OUT_DIM_1 = 1U;

static ge::graphStatus InferShapeGerV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeGerV2");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* yShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);


    // get output shapes
    gert::Shape* outShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    // 填充输出shape大小
    auto xSize = xShape->GetDim(IDX_0);
    auto ySize = yShape->GetDim(IDX_0);
    outShape->SetDimNum(OUT_DIMS);
    outShape->SetDim(OUT_DIM_0,xSize);
    outShape->SetDim(OUT_DIM_1,ySize);


    OP_LOGD(context->GetNodeName(), "End to do InferShapeGerV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GerV2).InferShape(InferShapeGerV2);
} // namespace ops