/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 */

/*!
 * \file div_v3_infershape.cpp
 * \brief DivV3 shape inference (broadcast already done in op_api layer)
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeDivV3(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDivV3");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    *yShape = *xShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDivV3");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DivV3).InferShape(InferShapeDivV3);

} // namespace ops
