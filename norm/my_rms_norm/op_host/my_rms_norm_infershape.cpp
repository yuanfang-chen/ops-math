/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeForMyRmsNorm(gert::InferShapeContext* context)
{
    OP_LOGI(context, "Begin InferShapeForMyRmsNorm");
    
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        OP_LOGE(context, "x input shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        OP_LOGE(context, "y output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    
    *yShape = *xShape;
    
    OP_LOGI(context, "InferShapeForMyRmsNorm completed successfully");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MyRmsNorm).InferShape(InferShapeForMyRmsNorm);

} // namespace ops
