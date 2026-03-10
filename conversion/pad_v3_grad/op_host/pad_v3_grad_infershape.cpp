/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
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
 * \file pad_v3_grad.cc
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "op_api/op_util.h"

using namespace ge;

namespace {
constexpr size_t INDEX_X = 0;
constexpr size_t INDEX_PADDINGS = 1;
constexpr size_t INDEX_Y = 0;
constexpr size_t INDEX_PADDINGS_CONTIGUOUS = 1;
constexpr size_t PAIR = 2;
}

namespace ops {
template <typename T>
static ge::graphStatus PadV3GradInfershape(const gert::InferShapeContext* context, const gert::Shape* x_shape,
                                           const gert::Tensor* paddings_tensor, gert::Shape* y_shape) {
  const T* paddings_value = paddings_tensor->GetData<T>();
  const size_t paddings_num = static_cast<size_t>(paddings_tensor->GetShapeSize());
  auto attrs = context->GetAttrs();
  OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
  const bool* paddings_contiguous = attrs->GetAttrPointer<bool>(INDEX_PADDINGS_CONTIGUOUS);
  OPS_CHECK_NULL_WITH_CONTEXT(context, paddings_contiguous);
  OP_LOGD(context->GetNodeName(), "Begin to do PadV3GradInfershape");
  OP_LOGD(context->GetNodeName(), "input x = %s", ToString(*x_shape).c_str());
  // input shape check
  size_t input_dim_size = static_cast<size_t>(x_shape->GetDimNum());
  // pad size check
  if (input_dim_size * PAIR != paddings_num) {
    std::string err_msg =
        ge::ConcatString("the paddings num must be twice of the input x rank. but paddings num is ",
                         ge::ConcatString(paddings_num), ", input x rank is ", ge::ConcatString(input_dim_size));
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT(context->GetNodeName(), OtherErrMsg(err_msg));
    return ge::GRAPH_FAILED;
  }
// infer by paddings_contiguous
  y_shape->SetDimNum(input_dim_size);
  int64_t index_cof = 1;
  int64_t index_offset = input_dim_size;
  if (*paddings_contiguous) {
    index_cof = PAIR;
    index_offset = 1;
  }
  for (size_t i = 0; i < input_dim_size; ++i) {
    auto pad_front = paddings_value[index_cof * i];
    auto pad_end = paddings_value[index_cof * i + index_offset];
    y_shape->SetDim(i, x_shape->GetDim(i) - pad_front - pad_end);
  }
  OP_LOGD(context->GetNodeName(), "output y = %s", ToString(*y_shape).c_str());
  OP_LOGD(context->GetNodeName(), "End to do PadV3GradInfershape");
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4PadV3Grad(gert::InferShapeContext* context) {
  const gert::Shape* x_shape = context->GetInputShape(INDEX_X);
  OPS_CHECK_NULL_WITH_CONTEXT(context, x_shape);
  gert::Shape* y_shape = context->GetOutputShape(INDEX_Y);
  OPS_CHECK_NULL_WITH_CONTEXT(context, y_shape);
  const gert::Tensor* paddings_tensor = context->GetInputTensor(INDEX_PADDINGS);
  OPS_CHECK_NULL_WITH_CONTEXT(context, paddings_tensor);
  ge::DataType paddings_dtype = paddings_tensor->GetDataType();
  switch (paddings_dtype) {
    case ge::DT_INT32: {
      return PadV3GradInfershape<int32_t>(context, x_shape, paddings_tensor, y_shape);
    }
    case ge::DT_INT64: {
      return PadV3GradInfershape<int64_t>(context, x_shape, paddings_tensor, y_shape);
    }
    default:
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(
          context->GetNodeName(),
          GetInputDtypeNotSupportErrMsg("paddings", "[int32, int64]", ToString(paddings_dtype).c_str()));
      return ge::GRAPH_FAILED;
  }
}

IMPL_OP_INFERSHAPE(PadV3Grad)
    .InferShape(InferShape4PadV3Grad)
    .InputsDataDependency({INDEX_PADDINGS});
}  // namespace ops