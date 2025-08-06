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
 * \file histogram_v2_infer.cpp
 * \brief
 */
#include "runtime_util.h"
#include "op_util.h"

using namespace ge;
namespace ops {
static constexpr int64_t BINS_IDX = 0;
static constexpr int64_t OUTPUT_IDX = 0;

static ge::graphStatus HistogramV2InferShapeFunc(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do HistogramV2InferShapeFunc");
    // 获取bins
    auto attr = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attr);
    int64_t bins = *(attr->GetAttrPointer<int64_t>(BINS_IDX));
    OP_LOGD(context->GetNodeName(), ConcatString("bins = ", bins));
    OP_CHECK(
        bins <= 0,
        VECTOR_INFER_SHAPE_INNER_ERR_REPORT(
            context->GetNodeName(), ConcatString("bins has to be positive, but get", bins)),
        return ge::GRAPH_FAILED);

    gert::Shape* y_shape = context->GetOutputShape(OUTPUT_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    y_shape->SetDimNum(1);
    y_shape->SetDim(0, bins);
    OP_LOGD(context->GetNodeName(), ConcatString("Output_shape = ", *y_shape));
    return ge::GRAPH_SUCCESS;
}

static graphStatus HistogramV2InferDataTypeFunc(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do HistogramV2InferDataTypeFunc");

    auto inputDtype = context->GetInputDataType(0);
    OP_LOGD(context->GetNodeName(), "x dtype: %s", ToString(inputDtype).c_str());
    OP_LOGD(context->GetNodeName(), "befer set y dtype: %s", ToString(context->GetOutputDataType(0)).c_str());
    context->SetOutputDataType(0, ge::DT_INT32);
    OP_LOGD(context->GetNodeName(), "after set y dtype: %s", ToString(context->GetOutputDataType(0)).c_str());
    OP_LOGD(context->GetNodeName(), "End to do HistogramV2InferDataTypeFunc end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HistogramV2).InferShape(HistogramV2InferShapeFunc).InferDataType(HistogramV2InferDataTypeFunc);
} // namespace ops
