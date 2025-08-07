/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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
 * \file right_shift_infershape.cpp
 * \brief
 */
#include "runtime_util.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeForRightShift(gert::InferShapeContext *context) {
  OP_LOGI(context->GetNodeName(), "Begin to do InferShapeForRightShift");
  const gert::Shape *x_shape = context->GetInputShape(kInputIndex0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);
  const gert::Shape *y_shape = context->GetInputShape(kInputIndex1);
  OPS_CHECK_NULL_WITH_CONTEXT(context, y_shape);
  gert::Shape *z_shape = context->GetOutputShape(kOutputIndex0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, z_shape);
  OP_LOGE_IF(!BroadcastShape(x_shape, y_shape, z_shape),
             ge::GRAPH_FAILED, context->GetNodeName(),
             "call BroadcastShape failed.");
  return GRAPH_SUCCESS; 
}

static ge::graphStatus InferDtypeForRightShift(gert::InferDataTypeContext* context) {
  OP_LOGI(context->GetNodeName(), "Begin to do InferDtypeForRightShift");
  const auto x_data_type = context->GetInputDataType(kInputIndex0);
  return context->SetOutputDataType(kOutputIndex0, x_data_type);
}

IMPL_OP_INFERSHAPE(RightShift)
    .InferShape(InferShapeForRightShift)
    .InferDataType(InferDtypeForRightShift);
}  // namespace ops

