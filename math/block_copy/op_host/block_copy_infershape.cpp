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
 * \file block_copy_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShape4BlockCopy(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4BlockCopy");
    // 获取输入shape
    auto kCache_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, kCache_shape);
    auto vCache_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, vCache_shape);

    auto kCacheOut_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, kCacheOut_shape);
    auto vCacheOut_shape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, vCacheOut_shape);

    // 填充输出shape大小
    auto kShapeSize = kCache_shape->GetDimNum();
    kCacheOut_shape->SetDimNum(kShapeSize);
    for (size_t i = 0; i < kShapeSize; i++) {
        int64_t dim = kCache_shape->GetDim(i);
        kCacheOut_shape->SetDim(i, dim);
    }
    // 填充输出shape大小
    auto vShapeSize = vCache_shape->GetDimNum();
    vCacheOut_shape->SetDimNum(vShapeSize);
    for (size_t i = 0; i < vShapeSize; i++) {
        int64_t dim = vCache_shape->GetDim(i);
        vCacheOut_shape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4BlockCopy");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BlockCopy).InferShape(InferShape4BlockCopy);
} // namespace ops
