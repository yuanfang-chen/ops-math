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
 * \file hans_decode_infer.cpp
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
static constexpr int PDF_NUMEL_LENGTH = 256;
static constexpr int ENCODE_BLOCK_LENGTH = 64;
static constexpr int INT32_BYTES = 4;
static constexpr int FP32_BYTES = 4;
static constexpr int FP16_BYTES = 2;

static ge::graphStatus InferShape4HansDecode(gert::InferShapeContext* context) {
  OP_LOGD(context->GetNodeName(), "Begin to do InferShape4HansDecode");

  // get input shapes
  const gert::Shape* mantissaShape = context->GetInputShape(IDX_0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, mantissaShape);
  // check output

  OP_LOGD(context->GetNodeName(), "End to do InferShape4HansDecode");
  return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4HansDecode(gert::InferDataTypeContext* context) {
  ge::DataType sizeDtype = context->GetInputDataType(IDX_0);
  context->SetOutputDataType(IDX_0, sizeDtype);
  return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HansDecode).InferShape(InferShape4HansDecode).InferDataType(InferDataType4HansDecode);
}  // namespace ops
