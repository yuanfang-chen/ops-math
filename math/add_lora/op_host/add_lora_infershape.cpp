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

static ge::graphStatus InferShape4AddLora(gert::InferShapeContext* context) {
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

static graphStatus InferDataType4AddLora(gert::InferDataTypeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4AddLora");

  context->SetOutputDataType(0, ge::DT_FLOAT16);

  OP_LOGD(context->GetNodeName(), "End to do InferDataType4AddLora");
  return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddLora).InferShape(InferShape4AddLora).InferDataType(InferDataType4AddLora);
}  // namespace ops