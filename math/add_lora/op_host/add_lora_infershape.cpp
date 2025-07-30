/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_lora_infer.cpp
 * \brief
 */
#include "runtime_util.h"
#include "op_util.h"
#include "op_log.h"

using namespace ge;

namespace ops {
static constexpr int64_t IDX_0 = 0;
static constexpr int64_t SIZE_1 = 1;
static constexpr size_t DIM_TWO = 2;

static ge::graphStatus InferShape4AddLora(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4AddLora");

    // get input shapes
    const gert::Shape* xShape = context->GetInputShape(IDX_0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);

    // get output shapes
    gert::Shape* yShape = context->GetOutputShape(IDX_0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, yShape);

    yShape->SetDimNum(DIM_TWO);
    for (size_t i = 0; i < DIM_TWO; i++) {
        int64_t dim = xShape->GetDim(i);
        yShape->SetDim(i, dim);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4AddLora");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddLora(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4AddLora");

    context->SetOutputDataType(0, ge::DT_FLOAT16);

    OP_LOGD(context->GetNodeName(), "End to do InferDataType4AddLora");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddLora).InferShape(InferShape4AddLora).InferDataType(InferDataType4AddLora);
} // namespace ops