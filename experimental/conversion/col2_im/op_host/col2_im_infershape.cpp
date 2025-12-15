/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Qiu Zhuang <@qiu-zhuang>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file col2_im_infer.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;

static ge::graphStatus InferShapeCol2Im(gert::InferShapeContext *context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeCol2Im");

    if (!context) {
        return ge::GRAPH_FAILED;
    }

    // get input shapes
    const gert::Shape *InputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, InputShape);

    // get output shapes
    gert::Shape *OutputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, OutputShape);
    
    if (!InputShape || !OutputShape) {
        return ge::GRAPH_FAILED;
    }

    // 输入: [N, C*kH*kW, L]
    if (InputShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }

    int32_t N = InputShape->GetDim(0);
    int32_t input_channels = InputShape->GetDim(1);
    
    // 获取输出尺寸和卷积参数
    int32_t H = 0;
    int32_t W = 0;
    int32_t kernel_h = 2;
    int32_t kernel_w = 2;

    auto attrPtr = context->GetAttrs();
    if (attrPtr) {
        if (attrPtr->GetInt(0)) {
            H = static_cast<int32_t>(*(attrPtr->GetInt(0)));
        }
        if (attrPtr->GetInt(1)) {
            W = static_cast<int32_t>(*(attrPtr->GetInt(1)));
        }
        if (attrPtr->GetInt(2)) {
            kernel_h = static_cast<int32_t>(*(attrPtr->GetInt(2)));
        }
        if (attrPtr->GetInt(3)) {
            kernel_w = static_cast<int32_t>(*(attrPtr->GetInt(3)));
        }
    }

    int32_t kernel_size = kernel_h * kernel_w;
    int32_t C = input_channels / kernel_size;

    // 输出: [N, C, H, W]
    std::vector<int64_t> outputDims = {N, C, H, W};

    OutputShape->SetDimNum(outputDims.size());
    for (size_t i = 0; i < outputDims.size(); ++i) {
        OutputShape->SetDim(i, outputDims[i]);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeCol2Im");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Col2Im).InferShape(InferShapeCol2Im);
} // namespace ops