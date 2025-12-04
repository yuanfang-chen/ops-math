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
 * \file log_softmax_grad_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {

constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeLogSoftmaxGrad(gert::InferShapeContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeLogSoftmaxGrad");

    // get input_dy shapes
    const gert::Shape* dyShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);

    // get output_z shapes
    gert::Shape* zShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShape);

    // 填充输出shape大小
    *zShape = *dyShape;
    OP_LOGD(context->GetNodeName(), "End to do InferShapeLogSoftmaxGrad");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(LogSoftmaxGrad).InferShape(InferShapeLogSoftmaxGrad);
}  // namespace ops