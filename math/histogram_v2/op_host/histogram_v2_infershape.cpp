/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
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

static ge::graphStatus HistogramV2InferShapeFunc(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do HistogramV2InferShapeFunc");
  // 获取bins
  auto attr = context->GetAttrs();
  OPS_CHECK_NULL_WITH_CONTEXT(context, attr);
  int64_t bins = *(attr->GetAttrPointer<int64_t>(BINS_IDX));
  OP_LOGD(context->GetNodeName(), ConcatString("bins = ", bins));
  OP_CHECK(bins <= 0,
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

static graphStatus HistogramV2InferDataTypeFunc (gert::InferDataTypeContext* context) {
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
}  // namespace ops
