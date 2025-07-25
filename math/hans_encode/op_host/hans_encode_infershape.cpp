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
 * \file hans_encode_infer.cpp
 * \brief
 */
#include "runtime_util.h"
#include "op_util.h"
#include "op_log.h"

using namespace ge;

namespace ops {
static constexpr int IDX_0 = 0;
static constexpr int IDX_1 = 1;
static constexpr int IDX_2 = 2;
static constexpr int IDX_3 = 3;

static ge::graphStatus InferShape4HansEncode(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do InferShape4HansEncode");
  // get input shapes
  const gert::Shape* inputShape = context->GetInputShape(IDX_0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, inputShape);
  OP_LOGD(context->GetNodeName(), "End to do InferShape4HansEncode");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4HansEncode(gert::InferDataTypeContext* context) {
  ge::DataType sizeDtype = context->GetInputDataType(IDX_0);
  context->SetOutputDataType(IDX_1, sizeDtype);
  context->SetOutputDataType(IDX_2, sizeDtype);
  context->SetOutputDataType(IDX_3, sizeDtype);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HansEncode).InferShape(InferShape4HansEncode).InferDataType(InferDataType4HansEncode);
}  // namespace ops
