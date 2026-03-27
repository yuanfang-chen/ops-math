/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file reduce_nansum_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeReduceNansum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeReduceNansum");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    
    // 获取keep_dims属性
    int32_t keepdims = 1;  // 默认值
    auto attrs = context->GetAttrs();
    if(attrs != nullptr) {
        if (attrs->GetInt(1)) {
            keepdims = *(attrs->GetInt(1));
        }
    }
    
    auto xShapeSize = xShape->GetDimNum();
    if(keepdims == 1) {
        yShape->SetDimNum(xShapeSize);
        // 根据axes属性设置输出shape
        int32_t axes = -1;  // 默认值
        if(attrs != nullptr && attrs->GetInt(0)) {
            axes = *(attrs->GetInt(0));
        }
        
        if(axes == -1){
            for(size_t i = 0; i < xShapeSize; i++){
                yShape->SetDim(i, 1);
            }
        }else{
            yShape->SetDim(axes, 1);
            if(axes == 0){
                yShape->SetDim(1, xShape->GetDim(1));
            }
            else{
                yShape->SetDim(0,xShape->GetDim(0));
            }
        }
    }else{
        yShape->SetDimNum(1);
        int32_t axes = -1;  // 默认值
        if(attrs != nullptr && attrs->GetInt(0)) {
            axes = *(attrs->GetInt(0));
        }
        
        if(axes == 0){
            yShape->SetDim(0, xShape->GetDim(1));
        }else if(axes == 1){
            yShape->SetDim(0,xShape->GetDim(0));
        }else{
            yShape->SetDim(0,1);
        } 
    }
    OP_LOGD(context->GetNodeName(), "End to do InferShapeReduceNansum");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReduceNansum).InferShape(InferShapeReduceNansum);
} // namespace ops
