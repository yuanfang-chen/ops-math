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
 * \file div_mod_infershape.cpp
 * \brief DivMod 算子的输出 shape 推导。
 *
 * 要求 x.shape == y.shape，输出 q 和 r 的 shape 与输入相同。
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/tiling_util.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;

/**
 * @brief 推导 DivMod 的输出 shape。
 *
 * 校验 x.shape == y.shape，然后将输出 q、r 的 shape 设为与输入相同。
 */
static ge::graphStatus InferShapeDivMod(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeDivMod");

    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* yShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    gert::Shape* qShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, qShape);
    gert::Shape* rShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, rShape);

    auto xStorage = Ops::Math::OpTiling::EnsureNotScalar(*xShape);
    auto yStorage = Ops::Math::OpTiling::EnsureNotScalar(*yShape);
    auto xRank = static_cast<int64_t>(xStorage.GetDimNum());
    auto yRank = static_cast<int64_t>(yStorage.GetDimNum());

    // 校验同形
    if (xRank != yRank) {
        OP_LOGE(context->GetNodeName(), "DivMod: x and y must have same rank");
        return GRAPH_FAILED;
    }
    for (int64_t i = 0; i < xRank; i++) {
        if (xStorage.GetDim(i) != yStorage.GetDim(i)) {
            OP_LOGE(context->GetNodeName(), "DivMod: x and y must have same shape");
            return GRAPH_FAILED;
        }
    }

    // 输出 shape = 输入 shape
    qShape->SetDimNum(xRank);
    rShape->SetDimNum(xRank);
    for (int64_t i = 0; i < xRank; i++) {
        qShape->SetDim(i, xStorage.GetDim(i));
        rShape->SetDim(i, xStorage.GetDim(i));
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeDivMod");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DivMod).InferShape(InferShapeDivMod);
} // namespace ops
