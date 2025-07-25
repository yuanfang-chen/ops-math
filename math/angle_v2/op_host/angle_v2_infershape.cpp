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
 * \file angle_v2_infer.cpp
 * \brief
 */
#include "runtime_util.h"
#include "op_util.h"

using namespace ge;
namespace ops {
static constexpr int64_t X_IDX = 0;
static constexpr int64_t Y_IDX = 0;

static ge::graphStatus AngleV2InferShapeFunc(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do AngleV2InferShapeFunc");
  // get input shapes
  const gert::Shape* xShape = context->GetInputShape(X_IDX);
  OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);

  // get output shapes
  gert::Shape* yShape = context->GetOutputShape(Y_IDX);
  OPS_CHECK_NULL_WITH_CONTEXT(context, yShape);

  *yShape = *xShape;
  OP_LOGD(context->GetNodeName(), "End to do AngleV2InferShapeFunc");
  return ge::GRAPH_SUCCESS;
}

static graphStatus AngleV2InferDataTypeFunc (gert::InferDataTypeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do AngleV2InferDataTypeFunc");

  auto inputDtype = context->GetInputDataType(X_IDX);
  OP_LOGD(context->GetNodeName(), "x dtype: %s", ToString(inputDtype).c_str());

  if (inputDtype == ge::DT_FLOAT16) {
    context->SetOutputDataType(Y_IDX, inputDtype);
  } else {
    context->SetOutputDataType(Y_IDX, ge::DT_FLOAT);
  }

  OP_LOGD(context->GetNodeName(), "y dtype: %s", ToString(context->GetOutputDataType(Y_IDX)).c_str());
  OP_LOGD(context->GetNodeName(), "End to do AngleV2InferDataTypeFunc end");
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AngleV2).InferShape(AngleV2InferShapeFunc).InferDataType(AngleV2InferDataTypeFunc);
}  // namespace ops
