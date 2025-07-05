/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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
 * \file runtime_util.cc
 * \brief
 */
#include "runtime_util.h"
#include "op_util.h"

using namespace ge;
namespace ops {
ge::graphStatus InferShape4Elewise(gert::InferShapeContext* context) {
  auto in_shape = context->GetInputShape(0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, in_shape);
  auto out_shape = context->GetOutputShape(0);
  OPS_CHECK_NULL_WITH_CONTEXT(context, out_shape);

  if (IsUnknownRank(in_shape)) {
    OP_LOGD(context->GetNodeName(), "input shape is UnknownRank, set output shape to (-2, )");
    return SetUnknownRank(out_shape);
  }

  *out_shape = *in_shape;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType4SingleOutBool(gert::InferDataTypeContext* context) {
  OP_LOGD(context->GetNodeName(), "do inferDataType for single output type is Bool.");
  context->SetOutputDataType(0, DT_BOOL);
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus CopyShapeInput2OutputWithIdx(gert::InferShapeContext* context, int64_t input_idx, int64_t output_idx) {
  auto in_shape = context->GetInputShape(input_idx);
  OPS_CHECK_NULL_WITH_CONTEXT(context, in_shape);
  auto out_shape = context->GetOutputShape(output_idx);
  OPS_CHECK_NULL_WITH_CONTEXT(context, out_shape);
  *out_shape = *in_shape;
  return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferShape4InIdxAndOutVector(gert::InferShapeContext* context, int64_t input_idx,
                                             const std::vector<int64_t>& output_idxs) {
  auto in_shape = context->GetInputShape(input_idx);
  OPS_CHECK_NULL_WITH_CONTEXT(context, in_shape);
  for (int64_t idx : output_idxs) {
    auto out_shape = context->GetOutputShape(idx);
    OPS_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    *out_shape = *in_shape;
  }
  return ge::GRAPH_SUCCESS;
}

std::string ShapeCannotBroadcastMsg(const gert::Shape& shape1, const gert::Shape& shape2) {
  std::string res = "shape ";
  res += ToString(shape1);
  res += " and ";
  res += ToString(shape2);
  res += " cannot broadcast!";
  return res;
}

static bool BroadcastDim(int64_t& dim1, const int64_t dim2) {
  /* column is dim1, row is dim2, matrix value is broadcast(dim1, dim2)
  dim -1  0  1  d2
  -1  -1  0 -1  d2
  0    0  0  0  E
  1   -1  0  1  d2
  d1  d1  E  d1 E
  */

  // no need to broadcast
  if (dim1 == dim2) {
    return true;
  }

  if ((dim1 != 1) && (dim2 != 1)) {
    // dynamic shape infershape
    if ((dim1 == -1) || (dim2 == -1)) {
      dim1 = (dim1 == -1) ? dim2 : dim1;
      return true;
    }

    string msg = ConcatString(dim1, " and ", dim2, " cannot broadcast!");
    VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastDim", msg);
    return false;
  }

  // static shape infershape
  dim1 = (dim1 == 1) ? dim2 : dim1;

  return true;
}

/*
 * @brief: broadcast new shape to output shape
 * @param [in] shape: const gert::Shape*, new shape to broadcast
 * @param [in/out] shape_output: gert::Shape*, output shape
 * @return succeed or not
 */
static bool BroadcastShapeToOutShape(const gert::Shape* shape, gert::Shape* shape_output) {
  OP_LOGD("BroadcastShapeToOutShape", "start broadcast %s to %s!", ToString(*shape).c_str(),
          ToString(*shape_output).c_str());

  if (IsUnknownRank(shape) || IsUnknownRank(shape_output)) {
    OP_LOGD("BroadcastShapeToOutShape", "the input shape is [-2], set output shape is [-2]!");
    SetUnknownRank(shape_output);
    return true;
  }

  size_t shape_len = shape->GetDimNum();
  size_t shape_y_len = shape_output->GetDimNum();
  if (shape_len > shape_y_len) {
    shape_output->SetDimNum(shape_len);
    size_t len_sub = shape_len - shape_y_len;
    for (size_t i = shape_y_len; i > 0; i--) {
      int64_t dim1 = shape->GetDim(len_sub + i - 1);
      int64_t dim2 = shape_output->GetDim(i - 1);
      if (!BroadcastDim(dim1, dim2)) {
        string msg = ConcatString(dim1, " and ", dim2, " cannot broadcast!");
        VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShapeToOutShape", msg);
        return false;
      }
      shape_output->SetDim(len_sub + i - 1, dim1);
    }
    for (size_t i = 0; i < len_sub; i++) {
      shape_output->SetDim(i, shape->GetDim(i));
    }
  } else {
    auto len_sub = shape_y_len - shape_len;
    for (size_t i = 0; i < shape_len; i++) {
      int64_t dim1 = shape_output->GetDim(len_sub + i);
      int64_t dim2 = shape->GetDim(i);
      if (!BroadcastDim(dim1, dim2)) {
        string msg = ConcatString(dim1, " and ", dim2, " cannot broadcast!");
        VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShapeToOutShape", msg);
        return false;
      }
      shape_output->SetDim(len_sub + i, dim1);
    }
  }
  return true;
}

bool BroadcastShape(const gert::Shape* in1_shape, const gert::Shape* in2_shape, gert::Shape* out_shape) {
  *out_shape = *in1_shape;

  OP_CHECK(!BroadcastShapeToOutShape(in2_shape, out_shape),
           VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShape", ShapeCannotBroadcastMsg(*in2_shape, *in1_shape)),
           return false);
  return true;
}

bool BroadcastShape(const std::vector<const gert::Shape*>& in_shapes, gert::Shape* out_shape) {
  size_t size = in_shapes.size();
  OP_CHECK(size == 0, VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShape", "in_shapes is empty!"), return false);
  *out_shape = *in_shapes[0];

  for (size_t i = 1; i < size; i++) {
    OP_CHECK(!BroadcastShapeToOutShape(in_shapes[i], out_shape),
             VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShape", ShapeCannotBroadcastMsg(*in_shapes[i], *out_shape)),
             return false);
  }

  return true;
}

bool BroadcastShape(const gert::Shape** in_shapes, size_t size, gert::Shape* out_shape) {
  OP_CHECK(size == 0, VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShape", "in_shapes is empty!"), return false);
  *out_shape = *in_shapes[0];

  for (size_t i = 1; i < size; i++) {
    OP_CHECK(!BroadcastShapeToOutShape(in_shapes[i], out_shape),
             VECTOR_INFER_SHAPE_INNER_ERR_REPORT("BroadcastShape", ShapeCannotBroadcastMsg(*in_shapes[i], *out_shape)),
             return false);
  }

  return true;
}

ge::graphStatus InferDtype4SameInput(gert::InferDataTypeContext* context) {
    OP_LOGD(context->GetNodeName(), "do inferDataType for output is same input");
    auto input_x_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, input_x_dtype);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckInputsIsScalar(const gert::InferShapeContext *context, const std::vector<size_t> &indices) {
  for (size_t index : indices) {
    const gert::Shape *index_shape = context->GetInputShape(index);
    OPS_CHECK_NULL_WITH_CONTEXT(context, index_shape);
    OP_LOGE_IF(!index_shape->IsScalar(), ge::GRAPH_FAILED, context->GetNodeName(),
               "input[%zu] must be scalar, but is %zuD.", index, index_shape->GetDimNum());
  }

  return GRAPH_SUCCESS;
}

ge::graphStatus Merge(const int64_t dim1, const int64_t dim2, int64_t& out) {
  if (dim1 == dim2) {
    out = dim1;
    return GRAPH_SUCCESS;
  }

  if (dim2 == UNKNOWN_DIM) {
    out = dim1;
    return GRAPH_SUCCESS;
  }

  if (dim1 == UNKNOWN_DIM) {
    out = dim2;
    return GRAPH_SUCCESS;
  }

  return GRAPH_FAILED;
}

static ge::graphStatus CheckUnknownDimAndValidate(const gert::Shape* s0, const gert::Shape* s1,
                                                  const std::string opName, bool& return_s0, bool& return_s1) {
  const size_t rank = s0->GetDimNum();
  OP_CHECK(s1->GetDimNum() != rank,
           VECTOR_INFER_SHAPE_INNER_ERR_REPORT(opName, ConcatString("different rank of first shape ", s0->GetDimNum(),
                                                                    " and the second shape rank ", s1->GetDimNum())),
           return GRAPH_FAILED);
  for (size_t i = 0; i < rank; i++) {
    int64_t d0 = s0->GetDim(i);
    int64_t d1 = s1->GetDim(i);
    if ((d0 == UNKNOWN_DIM) && (d1 != UNKNOWN_DIM)) {
      return_s0 = false;
    }
    if ((d1 == UNKNOWN_DIM) && (d0 != UNKNOWN_DIM)) {
      return_s1 = false;
    }
    if ((d0 != UNKNOWN_DIM) && (d1 != UNKNOWN_DIM) && (d0 != d1)) {
      std::string err_msg =
          ConcatString("different ", i, "th the first dim value ", d0, " and the second dim value ", d1);
      VECTOR_INFER_SHAPE_INNER_ERR_REPORT(opName, err_msg);
      return GRAPH_FAILED;
    }
  }
  return GRAPH_SUCCESS;
}

ge::graphStatus WithRankAtLeast(const gert::Shape* tensor, int64_t rank, 
                                gert::Shape* out_shape, const std::string opName) {
  if (rank > INT32_MAX) {
    OP_LOGE(opName, "rank[%ld] cannot exceed kint32max", rank);
    return GRAPH_FAILED;
  }
  int64_t size = static_cast<int64_t>(tensor->GetDimNum());
  if ((!IsUnknownRank(tensor)) && size < rank) {
    OP_LOGE(opName, "rank[%ld] must be at least [%ld]", size, rank);
    return GRAPH_FAILED;
  }
  *out_shape = *tensor;
  return GRAPH_SUCCESS;
}

graphStatus WithRank(const gert::Shape* tensor, int64_t rank, 
                     gert::Shape* out_shape, const std::string opName) {
  if (rank > INT32_MAX) {
    OP_LOGE(opName, "rank[%ld] cannot exceed kint32max", rank);
    return GRAPH_FAILED;
  }
  int64_t existing = static_cast<int64_t>(tensor->GetDimNum());
  if (IsUnknownRank(tensor)) {
    SetAllUnknownDim(rank, out_shape);
    return GRAPH_SUCCESS;
  }
  if (existing != rank) {
    OP_LOGE(opName, "rank[%ld] must be [%ld]", existing, rank);
    return GRAPH_FAILED;
  }
  *out_shape = *tensor;
  return GRAPH_SUCCESS;
}


graphStatus Add(int64_t dim1, int64_t dim2, int64_t& out) {
  if (dim1 == 0) {
    out = dim2;
  } else if (dim2 == 0) {
    out = dim1;
  } else if ((dim1 == UNKNOWN_DIM) || (dim2 == UNKNOWN_DIM)) {
    out = UNKNOWN_DIM;
  } else {
    const int64_t sum = dim1 + dim2;
    if (sum < 0) {
      return GRAPH_FAILED;
    }
    out = sum;
  }
  return GRAPH_SUCCESS;
}

graphStatus SubShapeUpdateStartAndEnd(SubShapePara& para, int64_t s_rank, const std::string opName) {
  int64_t start = para.start;
  int64_t end = para.end;
  int64_t stride = para.stride;
  if (start > s_rank) {
    start = s_rank;
  }
  if (end > s_rank) {
    end = s_rank;
  }
  if (stride < 0 && start == s_rank) {
    --start;
  }
  if (start < 0) {
    start += s_rank;
    if (start < 0) {
      OP_LOGE(opName, "invalid start[%ld] to get sub shape with rank[%ld]", 
              start - s_rank, s_rank);
      return GRAPH_FAILED;
    }
  }
  if (end < 0) {
    end += s_rank;
    if (end < 0) {
      OP_LOGE(opName, "invalid end[%ld] to get sub shape with rank[%ld]", 
              end - s_rank, s_rank);
      return GRAPH_FAILED;
    }
  }
  if (stride > 0 && start > end) {
    OP_LOGE(opName, "start[%ld] should be less than end[%ld] at positive stride[%ld]",
            start, end, stride);
    return GRAPH_FAILED;
  } else if (stride < 0 && start < end) {
    OP_LOGE(opName, "start[%ld] should be greater than end[%ld] at negative stride[%ld]",
            start, end, stride);
    return GRAPH_FAILED;
  }
  return GRAPH_SUCCESS;
}

graphStatus SubShape(const gert::Shape* s,
                     SubShapePara& para, 
                     gert::Shape* out, 
                     const std::string opName) {
  int64_t &start = para.start;
  int64_t &end = para.end;
  int64_t stride = para.stride;
  int64_t s_rank = s->GetDimNum();
  if (s_rank > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
    OP_LOGE(opName, "rank[%ld] cannot exceed kint32max", s_rank);
  }
  if (start == 0 && stride == 1 &&
      ((!IsUnknownRank(s) && end >= s_rank) ||
      (end == std::numeric_limits<int64_t>::max()))) {
    gert::Shape out_shape = *s;
    *out = out_shape;
    return GRAPH_SUCCESS;
  }
  OP_LOGE_IF(SubShapeUpdateStartAndEnd(para, s_rank , opName) != GRAPH_SUCCESS,
             ge::GRAPH_FAILED, opName, "update start and end failed.");
  std::vector<int64_t> out_dims;
  out->SetDimNum(0);
  for (int64_t i = start; (stride > 0 ? i < end : i > end); i += stride) {
    out->AppendDim(s->GetDim(i));
  }
  return GRAPH_SUCCESS;
}

ge::graphStatus Merge(const gert::Shape* s0, const gert::Shape* s1, gert::Shape* out, const std::string opName) {
  if (s0 == nullptr || s1 == nullptr || out == nullptr) {
    OP_LOGE(opName, "s0 or s1 or out is nullptr, please check!");
    return GRAPH_FAILED;
  }

  if (IsUnknownRank(s1)) {
    *out = *s0;
    return GRAPH_SUCCESS;
  }

  if (IsUnknownRank(s0)) {
    *out = *s1;
    return GRAPH_SUCCESS;
  }

  if (*s0 == *s1) {
    *out = *s0;
    return GRAPH_SUCCESS;
  }

  // Check if each dims equal
  bool return_s0 = true;
  bool return_s1 = true;
  if (CheckUnknownDimAndValidate(s0, s1, opName, return_s0, return_s1) != GRAPH_SUCCESS) {
    return GRAPH_FAILED;
  }

  if (return_s0 || return_s1) {
    *out = return_s0 ? *s0 : *s1;
    return GRAPH_SUCCESS;
  }

  // Merge dims
  const size_t rank = s0->GetDimNum();
  std::vector<int64_t> dims(rank, 0);
  for (size_t i = 0; i < rank; ++i) {
    OP_CHECK(Merge(s0->GetDim(i), s1->GetDim(i), dims[i]) == GRAPH_FAILED,
             VECTOR_INFER_SHAPE_INNER_ERR_REPORT(opName, ConcatString("merge ", i, "th dim failed, first dim value",
                                                                      s0->GetDim(i), " and the second dim value ", s1->GetDim(i))),
             return GRAPH_FAILED);
  }

  out->SetDimNum(rank);
  for (size_t i = 0UL; i < rank; ++i) {
    out->SetDim(i, dims[i]);
  }

  return GRAPH_SUCCESS;
}

ge::graphStatus SubShape(const gert::Shape *s, StridedInterval &interval, const std::string op_name, gert::Shape *out) {
  OP_LOGE_IF((s == nullptr || out == nullptr), ge::GRAPH_FAILED, op_name, "The input or output shape is nullptr.");

  OP_LOGE_IF(s->GetDimNum() > INT32_MAX, ge::GRAPH_FAILED, op_name, "rank [%zu] cannot exceed maximum vaue of int32.",
             s->GetDimNum());

  OP_LOGI(op_name, "Interval [%ld, %ld) with a step size of stride:%ld", interval.start, interval.end, interval.stride);

  const int64_t rank = static_cast<int64_t>(s->GetDimNum());
  if (IsUnknownRank(s) ||
      (interval.start == 0 && ((interval.end >= rank) || interval.end == std::numeric_limits<int64_t>::max()))) {
    *out = *s;
    return GRAPH_SUCCESS;
  }

  if (interval.start > rank) {
    interval.start = rank;
  }

  if (interval.end > rank) {
    interval.end = rank;
  }

  if (interval.stride < 0 && (interval.start == rank)) {
    --interval.start;
  }

  if (interval.start < 0) {
    interval.start = rank + interval.start;
    OP_LOGE_IF(interval.start < 0, ge::GRAPH_FAILED, op_name, "invalid start[%ld] to get sub shape with rank[%ld].",
               interval.start - rank, rank);
  }

  if (interval.end < 0) {
    interval.end = rank + interval.end;
    OP_LOGE_IF(interval.end < 0, ge::GRAPH_FAILED, op_name, "invalid end[%ld] to get sub shape with rank[%ld].",
               interval.end - rank, rank);
  }

  OP_LOGE_IF(((interval.stride > 0) && (interval.start > interval.end)), ge::GRAPH_FAILED, op_name,
             "start[%ld] should be less than end[%ld] at positive stride[%ld].", interval.start, interval.end,
             interval.stride);
  OP_LOGE_IF(((interval.stride < 0) && (interval.start < interval.end)), ge::GRAPH_FAILED, op_name,
             "start[%ld] should be greater than end[%ld] at negative stride[%ld].", interval.start, interval.end,
             interval.stride);

  out->SetDimNum(0);
  uint32_t loop_count = 0U;
  for (int64_t i = interval.start; interval.stride > 0 ? i < interval.end : i > interval.end; i += interval.stride) {
    out->AppendDim(s->GetDim(i));
    loop_count++;
    if (loop_count == kMaxLoopCount) {
      OP_LOGW(op_name, "Loop iterations exceed the maximum limit of %zu", kMaxLoopCount);
      break;
    }
  }
  return GRAPH_SUCCESS;
}

bool ShapeFullDefined(const gert::Shape* check_shape) {
  if (IsUnknownRank(check_shape)) {
    return false;
  }
  if (IsUnknownShape(check_shape)) {
    return false;
  }
  return true;
}

ge::graphStatus Concatenate(const gert::Shape* s1, const gert::Shape* s2, gert::Shape* out) {
  if (s1 == nullptr || s2 == nullptr || out == nullptr) {
    return GRAPH_FAILED;
  } 

  size_t s1_rank = s1->GetDimNum();
  size_t s2_rank = s2->GetDimNum();
  size_t rank = s1_rank + s2_rank;

  out->SetDimNum(rank);
  for (size_t i = 0; i < s1_rank; ++i) {
    out->SetDim(i, s1->GetDim(i));
  }
  for (size_t i = 0; i < s2_rank; ++i) {
    out->SetDim(s1_rank + i, s2->GetDim(i));
  }
  return GRAPH_SUCCESS;
}
}  // namespace ops