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
 * \file my_apply_adamw_graph_infer.cpp
 * \brief MyApplyAdamw 算子图模式类型推导实现
 */

#include "infershape_elewise_util.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

/**
 * @brief 推导输出 Shape
 * 
 * AdamW 算子的输出 shape 与输入 var 的 shape 相同
 * 
 * @param context Shape 推导上下文
 * @return ge::graphStatus 推导结果
 */
static ge::graphStatus InferShapeForMyApplyAdamw(gert::InferShapeContext* context)
{
    // 获取输入 var 的 shape
    const gert::StorageShape* varShape = context->GetInputShape(0);
    if (varShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输出 var_out 的 shape 与输入 var 相同
    gert::StorageShape* varOutShape = context->GetOutputShape(0);
    if (varOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *varOutShape = *varShape;

    // 输出 exp_avg_out 的 shape 与输入 var 相同
    gert::StorageShape* expAvgOutShape = context->GetOutputShape(1);
    if (expAvgOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *expAvgOutShape = *varShape;

    // 输出 exp_avg_sq_out 的 shape 与输入 var 相同
    gert::StorageShape* expAvgSqOutShape = context->GetOutputShape(2);
    if (expAvgSqOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *expAvgSqOutShape = *varShape;

    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 推导输出数据类型
 * 
 * AdamW 算子的输出数据类型与输入 var 的数据类型相同
 * 
 * @param context 数据类型推导上下文
 * @return ge::graphStatus 推导结果
 */
static ge::graphStatus InferDataTypeForMyApplyAdamw(gert::InferDataTypeContext* context)
{
    // 获取输入 var 的数据类型
    const ge::DataType inputDtype = context->GetInputDataType(0);

    // 输出 var_out 的数据类型与输入 var 相同
    context->SetOutputDataType(0, inputDtype);
    
    // 输出 exp_avg_out 的数据类型与输入 var 相同
    context->SetOutputDataType(1, inputDtype);
    
    // 输出 exp_avg_sq_out 的数据类型与输入 var 相同
    context->SetOutputDataType(2, inputDtype);

    return ge::GRAPH_SUCCESS;
}

// 注册算子实现
IMPL_OP(MyApplyAdamw)
    .InferShape(InferShapeForMyApplyAdamw)
    .InferDataType(InferDataTypeForMyApplyAdamw);

} // namespace ops