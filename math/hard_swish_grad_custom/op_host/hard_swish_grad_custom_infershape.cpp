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
 * ile hard_swish_grad_custom_infershape.cpp
 * rief
 */

#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
static ge::graphStatus InferShape4HardSwishGradCustom(gert::InferShapeContext* context) {
    auto dyShape = context->GetInputShape(0);
    auto xShape = context->GetInputShape(1);
    if (dyShape->GetDimNum() != xShape->GetDimNum()) {
        OP_LOGE(context->GetNodeName(), "dy and x must have the same rank");
        return ge::GRAPH_FAILED;
    }
    for (int32_t i = 0; i < dyShape->GetDimNum(); i++) {
        if (dyShape->GetDim(i) != xShape->GetDim(i)) {
            OP_LOGE(context->GetNodeName(), "dy and x must have the same shape");
            return ge::GRAPH_FAILED;
        }
    }
    context->SetOutputShape(0, *dyShape);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HardSwishGradCustom).InferShape(InferShape4HardSwishGradCustom);
}