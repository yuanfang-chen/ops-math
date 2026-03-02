/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_infershape.cpp
 * \brief MyApplyAdamW infer shape implementation
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeForMyApplyAdamW(gert::InferShapeContext* context)
{
    OP_LOGI(context, "Begin InferShapeForMyApplyAdamW");
    
    // 获取输入 shape
    auto varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);
    
    // 输出 shape 与输入 var shape 相同
    auto varOutShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);
    *varOutShape = *varShape;
    
    auto mOutShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);
    *mOutShape = *varShape;
    
    auto vOutShape = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, vOutShape);
    *vOutShape = *varShape;
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MyApplyAdamW).InferShape(InferShapeForMyApplyAdamW);

} // namespace ops