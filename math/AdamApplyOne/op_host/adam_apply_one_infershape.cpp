/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShapeForAdamApplyOne(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeForAdamApplyOne");

    const gert::Shape* mShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, mShape);

    gert::Shape* mOutShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);
    
    gert::Shape* vOutShape = context->GetOutputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, vOutShape);

    auto mShapeSize = mShape->GetDimNum();
    mOutShape->SetDimNum(mShapeSize);
    for (size_t i = 0; i < mShapeSize; i++) {
        int64_t dim = mShape->GetDim(i);
        mOutShape->SetDim(i, dim);
        vOutShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShapeForAdamApplyOne");
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAdamApplyOne(gert::InferDataTypeContext* context)
{
    const ge::DataType mDataType = context->GetInputDataType(IDX_0);
    context->SetOutputDataType(IDX_0, mDataType);
    context->SetOutputDataType(IDX_1, mDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdamApplyOne).InferShape(InferShapeForAdamApplyOne).InferDataType(InferDataTypeForAdamApplyOne);
}
