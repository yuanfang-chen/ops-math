/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file im2_col_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {    

static ge::graphStatus InferShapeIm2Col(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeIm2Col");

    // get input shapes
    const gert::Shape *InputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, InputShape);

    // get output shapes
    gert::Shape *OutputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, OutputShape);

    if (!InputShape || !OutputShape) {
        return ge::GRAPH_FAILED;
    }

    // 获取卷积参数
    int32_t kernel_h = 2;
    int32_t kernel_w = 2;
    int32_t stride_val = 1;
    int32_t padding_val = 0;

    auto attrPtr = context->GetAttrs();
    if (attrPtr) {
        // 假设属性顺序为: kernel_h, kernel_w, stride_val, padding_val
        if (attrPtr->GetInt(0)) {
            kernel_h = static_cast<int32_t>(*(attrPtr->GetInt(0)));
        }
        if (attrPtr->GetInt(1)) {
            kernel_w = static_cast<int32_t>(*(attrPtr->GetInt(1)));
        }
        if (attrPtr->GetInt(2)) {
            stride_val = static_cast<int32_t>(*(attrPtr->GetInt(2)));
        }
        if (attrPtr->GetInt(3)) {
            padding_val = static_cast<int32_t>(*(attrPtr->GetInt(3)));
        }
    }

    // 解析输入形状
    auto dimNum = InputShape->GetDimNum();
    if (dimNum < 2) {
        return ge::GRAPH_FAILED;
    }

    int32_t H = InputShape->GetDim(dimNum - 2);
    int32_t W = InputShape->GetDim(dimNum - 1);
    int32_t C = 1;
    if (dimNum >= 4) {
        C = InputShape->GetDim(1);
    }

    // 计算输出形状 [N, C*kH*kW, L]
    int32_t out_H = (H + 2 * padding_val - kernel_h) / stride_val + 1;
    int32_t out_W = (W + 2 * padding_val - kernel_w) / stride_val + 1;
    int32_t L = out_H * out_W;
    int32_t output_channels = C * kernel_h * kernel_w;

    // 设置输出形状
    std::vector<int64_t> outputDims;
    if (dimNum == 4) {
        outputDims = {InputShape->GetDim(0), output_channels, L};
    } else if (dimNum == 3) {
        outputDims = {InputShape->GetDim(0), output_channels, L};
    } else { // dimNum == 2
        outputDims = {1, output_channels, L};
    }

    OutputShape->SetDimNum(outputDims.size());
    for (size_t i = 0; i < outputDims.size(); ++i) {
        OutputShape->SetDim(i, outputDims[i]);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeIm2Col");
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Im2Col).InferShape(InferShapeIm2Col);
} // namespace ops