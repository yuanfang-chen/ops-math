/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 */

/*!
 * \file bitwise_and_infershape.cpp
 * \brief BitwiseAnd op infer shape
*/
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;

static ge::graphStatus InferShapeBitwiseAnd(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeBitwiseAnd");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* yShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 校验输入形状一致性
    if (xShape->GetDimNum() != yShape->GetDimNum()) {
        OP_LOGE(context, "Input x dim num(%zu) != y dim num(%zu)", xShape->GetDimNum(), yShape->GetDimNum());
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < xShape->GetDimNum(); i++) {
        if (xShape->GetDim(i) != yShape->GetDim(i)) {
            OP_LOGE(context, "Input x dim[%zu](%lld) != y dim[%zu](%lld)", i, xShape->GetDim(i), i, yShape->GetDim(i));
            return ge::GRAPH_FAILED;
        }
    }

    // 填充输出shape
    gert::Shape* outShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    *outShape = *xShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeBitwiseAnd");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BitwiseAnd).InferShape(InferShapeBitwiseAnd);
}