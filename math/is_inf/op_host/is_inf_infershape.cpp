/**
 * Copyright(c) Huawei Technologies Co., Ltd.2025. All rights reserved.
 * This File is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License");
 * Please refer to the Licence for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file is_inf_infer.cpp
 * \brief
 */
 
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShape4IsInf(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do IsInfInferShape");
    auto inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    auto outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    *outShape = *inShape;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4SingleOutBool2(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, DT_BOOL);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(IsInf).InferShape(InferShape4IsInf).InferDataType(InferDataType4SingleOutBool2);
} // namespace ops