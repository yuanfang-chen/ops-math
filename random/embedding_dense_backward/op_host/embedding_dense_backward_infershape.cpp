/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_backward_infershape.cpp
 * \brief embedding_dense_backward infer shape implementation
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;

static ge::graphStatus InferShapeEmbeddingDenseBackward(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeEmbeddingDenseBackward");

    // 获取属性
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    // num_weights 属性
    auto numWeightsAttr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, numWeightsAttr);
    int64_t numWeights = *numWeightsAttr;

    // 获取输入 grad shape
    const gert::Shape* gradShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    
    // grad shape 应该是 [num_indices, embedding_dim]
    if (gradShape->GetDimNum() != 2) {
        OP_LOGE(context, "grad shape dim should be 2, but got %zu", gradShape->GetDimNum());
        return GRAPH_FAILED;
    }
    
    int64_t embeddingDim = gradShape->GetDim(1);

    // 获取输出 grad_weight shape
    gert::Shape* gradWeightShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradWeightShape);

    // 输出 shape = [num_weights, embedding_dim]
    gradWeightShape->SetDimNum(2);
    gradWeightShape->SetDim(0, numWeights);
    gradWeightShape->SetDim(1, embeddingDim);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeEmbeddingDenseBackward");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(EmbeddingDenseBackward).InferShape(InferShapeEmbeddingDenseBackward);

} // namespace ops
