/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in root of software repository for full text of the License.
 */
/*!
 * \file apply_adam_w_v2_graph_infer.cpp
 * \brief apply_adam_w_v2 operator graph infer resource
 */

#include "infershape_elewise_util.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static ge::graphStatus InferDataType4ApplyAdamWV2(gert::InferDataTypeContext* context)
{
    // 输出数据类型与输入 var 相同
    auto varDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, varDtype);  // var_out
    context->SetOutputDataType(1, varDtype);  // m_out
    context->SetOutputDataType(2, varDtype);  // v_out
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4ApplyAdamWV2(gert::InferShapeContext* context)
{
    // 输出形状与输入 var 相同（原地更新）
    auto varShape = context->GetInputShape(0);
    context->SetOutputShape(0, varShape);  // var_out
    context->SetOutputShape(1, varShape);  // m_out
    context->SetOutputShape(2, varShape);  // v_out
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ApplyAdamWV2)
    .InferDataType(InferDataType4ApplyAdamWV2)
    .InferShape(InferShape4ApplyAdamWV2);

}; // namespace ops
