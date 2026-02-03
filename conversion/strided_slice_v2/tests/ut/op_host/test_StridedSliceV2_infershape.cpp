/**
 * Copyright (C) 2020. Huawei Technologies Co., Ltd. All rights reserved.

 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0. You may not use this file except in compliance with the License.

 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * @file test_strided_slice_v2_proto.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */

#include <iostream>
#include <gtest/gtest.h>
#include "op_proto_test_util.h"
#include "array_ops.h"
#include "selection_ops.h"
#include <string>
#include <vector>
#include "common/utils/ut_op_common.h"
#include "graph_dsl/graph_dsl.h"
#include "util/util.h"

using namespace ut_util;
using namespace std;

class strided_slice_v2 : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "strided_slice_v2 SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "strided_slice_v2 TearDown" << std::endl;
  }

template <typename T>
void test(const vector<int64_t>& input_shape, const vector<T>& begin, const vector<T>& end, const vector<T>& axes, const vector<T>& strides,
            int32_t begin_mask, int32_t end_mask, int32_t ellipsis_mask, int32_t new_axis_mask,
            int32_t shrink_axis_mask, const vector<std::pair<int64_t, int64_t>>& shape_range,
            vector<int64_t>& output_shape, vector<std::pair<int64_t, int64_t>>& output_range,
            vector<int64_t>& output_shape_runtime2, bool test_runtime2 = true) {
    ge::op::StridedSliceV2 op;
    auto tensor_desc =
        create_desc_shape_range(input_shape, ge::DT_FLOAT16, ge::FORMAT_ND, input_shape, ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("x", tensor_desc);
    auto begin_dtype = ge::DT_INT32;
    if (sizeof(T) == sizeof(int64_t)) {
      begin_dtype = ge::DT_INT64;
    }

    if (!begin.empty()) {
      ge::Tensor constTensorBegin;
      ge::TensorDesc constDescBegin(ge::Shape({static_cast<int64_t>(begin.size())}), ge::FORMAT_ND, begin_dtype);
      constDescBegin.SetSize(begin.size() * sizeof(T));
      constTensorBegin.SetTensorDesc(constDescBegin);
      constTensorBegin.SetData((uint8_t*)begin.data(), begin.size() * sizeof(T));
      auto input_begin = ge::op::Constant().set_attr_value(constTensorBegin);
      op.set_input_begin(input_begin);
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      descBegin.SetOriginShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      op.UpdateInputDesc("begin", descBegin);
    } else {
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      // descBegin.SetShape(ge::Shape({-1}));
      // descBegin.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("begin", descBegin);
    }

    if (!end.empty()) {
      ge::Tensor constTensorEnd;
      ge::TensorDesc constDescEnd(ge::Shape({static_cast<int64_t>(end.size())}), ge::FORMAT_ND, begin_dtype);
      constDescEnd.SetShape(ge::Shape({static_cast<int64_t>(end.size())}));
      constDescEnd.SetSize(end.size() * sizeof(T));
      constTensorEnd.SetTensorDesc(constDescEnd);
      constTensorEnd.SetData((uint8_t*)end.data(), end.size() * sizeof(T));
      auto input_size = ge::op::Constant().set_attr_value(constTensorEnd);
      op.set_input_end(input_size);
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({static_cast<int64_t>(end.size())}));
      descEnd.SetOriginShape(ge::Shape({static_cast<int64_t>(end.size())}));
      op.UpdateInputDesc("end", descEnd);
    } else {
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      // descEnd.SetShape(ge::Shape({-1}));
      // descEnd.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("end", descEnd);
    }
    if (!axes.empty()) {
      ge::Tensor constTensorAxes;
      ge::TensorDesc constDescAxes(ge::Shape({static_cast<int64_t>(axes.size())}), ge::FORMAT_ND, begin_dtype);
      constDescAxes.SetShape(ge::Shape({static_cast<int64_t>(axes.size())}));
      constDescAxes.SetSize(axes.size() * sizeof(T));
      constTensorAxes.SetTensorDesc(constDescAxes);
      constTensorAxes.SetData((uint8_t*)axes.data(), axes.size() * sizeof(T));
      auto input_size = ge::op::Constant().set_attr_value(constTensorAxes);
      op.set_input_axes(input_size);
      auto descAxes = op.GetInputDesc("axes");
      descAxes.SetDataType(begin_dtype);
      descAxes.SetShape(ge::Shape({static_cast<int64_t>(axes.size())}));
      descAxes.SetOriginShape(ge::Shape({static_cast<int64_t>(axes.size())}));
      op.UpdateInputDesc("axes", descAxes);
    } else {
      auto descAxes = op.GetInputDesc("axes");
      descAxes.SetDataType(begin_dtype);
      // descAxes.SetShape(ge::Shape({-1}));
      // descAxes.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("axes", descAxes);
    }

    if (!strides.empty()) {
      ge::Tensor constTensorStride;
      ge::TensorDesc constDescStride(ge::Shape({static_cast<int64_t>(strides.size())}), ge::FORMAT_ND, begin_dtype);
      constDescStride.SetShape(ge::Shape({static_cast<int64_t>(strides.size())}));
      constDescStride.SetSize(strides.size() * sizeof(T));
      constTensorStride.SetTensorDesc(constDescStride);
      constTensorStride.SetData((uint8_t*)strides.data(), strides.size() * sizeof(T));
      auto input_size = ge::op::Constant().set_attr_value(constTensorStride);
      op.set_input_strides(input_size);
      auto descStride = op.GetInputDesc("strides");
      descStride.SetDataType(begin_dtype);
      descStride.SetShape(ge::Shape({static_cast<int64_t>(strides.size())}));
      descStride.SetOriginShape(ge::Shape({static_cast<int64_t>(strides.size())}));
      op.UpdateInputDesc("strides", descStride);
    } else {
      auto descStride = op.GetInputDesc("strides");
      descStride.SetDataType(begin_dtype);
      // descStride.SetShape(ge::Shape({-1}));
      // descStride.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("strides", descStride);
    }

    op.SetAttr("begin_mask", begin_mask);
    op.SetAttr("end_mask", end_mask);
    op.SetAttr("ellipsis_mask", ellipsis_mask);
    op.SetAttr("new_axis_mask", new_axis_mask);
    op.SetAttr("shrink_axis_mask", shrink_axis_mask);

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
    output_shape = output_desc.GetShape().GetDims();
    EXPECT_EQ(output_desc.GetShapeRange(output_range), ge::GRAPH_SUCCESS);

    // runtime 2.0
    if (test_runtime2) {
      Runtime2TestParam param;
      param.attrs = {"begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask", "shrink_axis_mask"};
      param.input_const = {false, true, true, true, true};
      EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
      output_desc = op.GetOutputDescByName("y");
      output_shape_runtime2 = output_desc.GetShape().GetDims();
    }
  }
  template<typename T>
  void test_dynamic(const vector<int64_t> &input_shape,
            const vector<T> &begin,
            const vector<T> &end,
            const vector<T> &strides,
            const vector<T> &axes,
            const bool has_strides,
            const bool has_axes,
            const vector<std::pair<int64_t, int64_t>> &shape_range,
            vector<int64_t> &output_shape,
            vector<std::pair<int64_t, int64_t>> &output_range) {
    ge::op::StridedSliceV2 op;
    auto tensor_desc = create_desc_shape_and_origin_shape_range(input_shape,
                                                                ge::DT_FLOAT16, ge::FORMAT_ND,
                                                                input_shape,
                                                                ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("x", tensor_desc);
    auto begin_dtype = ge::DT_INT32;
    if (sizeof(T) == sizeof(int64_t)) {
      begin_dtype = ge::DT_INT64;
    }

    if (!begin.empty()) {
      ge::Tensor constTensorBegin;
      ge::TensorDesc constDescBegin(ge::Shape({static_cast<int64_t>(begin.size())}), ge::FORMAT_ND, begin_dtype);
      constDescBegin.SetOriginShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      constDescBegin.SetSize(begin.size() * sizeof(T));
      constTensorBegin.SetTensorDesc(constDescBegin);
      constTensorBegin.SetData((uint8_t*)begin.data(), begin.size() * sizeof(T));
      auto input_begin = ge::op::Constant().set_attr_value(constTensorBegin);
      op.set_input_begin(input_begin);
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      descBegin.SetOriginShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      op.UpdateInputDesc("begin", descBegin);
    } else {
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({-1}));
      descBegin.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("begin", descBegin);
    }

    if (!end.empty()) {
      ge::Tensor constTensorEnd;
      ge::TensorDesc constDescEnd(ge::Shape({static_cast<int64_t>(end.size())}), ge::FORMAT_ND, begin_dtype);
      constDescEnd.SetShape(ge::Shape({static_cast<int64_t>(end.size())}));
      constDescEnd.SetOriginShape(ge::Shape({static_cast<int64_t>(end.size())}));
      constDescEnd.SetSize(end.size() * sizeof(T));
      constTensorEnd.SetTensorDesc(constDescEnd);
      constTensorEnd.SetData((uint8_t*)end.data(), end.size() * sizeof(T));
      auto input_size = ge::op::Constant().set_attr_value(constTensorEnd);
      op.set_input_end(input_size);
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({static_cast<int64_t>(end.size())}));
      descEnd.SetOriginShape(ge::Shape({static_cast<int64_t>(end.size())}));
      op.UpdateInputDesc("end", descEnd);
    } else {
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({-1}));
      descEnd.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("end", descEnd);
    }

    if (has_strides) {
      if (!strides.empty()) {
        ge::Tensor constTensorStride;
        ge::TensorDesc constDescStride(ge::Shape({static_cast<int64_t>(strides.size())}), ge::FORMAT_ND, begin_dtype);
        constDescStride.SetShape(ge::Shape({static_cast<int64_t>(strides.size())}));
        constDescStride.SetOriginShape(ge::Shape({static_cast<int64_t>(strides.size())}));
        constDescStride.SetSize(strides.size() * sizeof(T));
        constTensorStride.SetTensorDesc(constDescStride);
        constTensorStride.SetData((uint8_t*)strides.data(), strides.size() * sizeof(T));
        auto input_size = ge::op::Constant().set_attr_value(constTensorStride);
        op.set_input_strides(input_size);
        auto descStride = op.GetInputDesc("strides");
        descStride.SetDataType(begin_dtype);
        descStride.SetShape(ge::Shape({static_cast<int64_t>(strides.size())}));;
        descStride.SetOriginShape(ge::Shape({static_cast<int64_t>(strides.size())}));;
        op.UpdateInputDesc("strides", descStride);
      } else {
        auto descStride = op.GetInputDesc("strides");
        descStride.SetDataType(begin_dtype);
        descStride.SetShape(ge::Shape({-1}));;
        descStride.SetOriginShape(ge::Shape({-1}));
        op.UpdateInputDesc("strides", descStride);
      }
    }

    if (has_axes) {
      if (!axes.empty()) {
        ge::Tensor constTensorAxes;
        ge::TensorDesc constDescAxes(ge::Shape({static_cast<int64_t>(axes.size())}), ge::FORMAT_ND, begin_dtype);
        constDescAxes.SetShape(ge::Shape({static_cast<int64_t>(axes.size())}));
        constDescAxes.SetOriginShape(ge::Shape({static_cast<int64_t>(axes.size())}));
        constDescAxes.SetSize(axes.size() * sizeof(T));
        constTensorAxes.SetTensorDesc(constDescAxes);
        constTensorAxes.SetData((uint8_t*)axes.data(), axes.size() * sizeof(T));
        auto input_size = ge::op::Constant().set_attr_value(constTensorAxes);
        op.set_input_axes(input_size);
        auto descAxes = op.GetInputDesc("axes");
        descAxes.SetDataType(begin_dtype);
        descAxes.SetShape(ge::Shape({static_cast<int64_t>(axes.size())}));;
        descAxes.SetOriginShape(ge::Shape({static_cast<int64_t>(axes.size())}));
        op.UpdateInputDesc("axes", descAxes);
      } else {
        auto descAxes = op.GetInputDesc("axes");
        descAxes.SetDataType(begin_dtype);
        descAxes.SetShape(ge::Shape({-1}));;
        descAxes.SetOriginShape(ge::Shape({-1}));
        op.UpdateInputDesc("axes", descAxes);
      }
    }

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
    output_shape = output_desc.GetShape().GetDims();
    EXPECT_EQ(output_desc.GetShapeRange(output_range), ge::GRAPH_SUCCESS);
  }

  template<typename T>
  void test_static(const vector<int64_t> &input_shape,
            const vector<T> &begin,
            const vector<T> &end,
            const vector<T> &strides,
            const vector<T> &axes,
            const bool has_strides,
            const bool has_axes,
            const vector<std::pair<int64_t, int64_t>> &shape_range,
            vector<int64_t> &output_shape,
            vector<std::pair<int64_t, int64_t>> &output_range) {
    ge::op::StridedSliceV2 op;
    auto tensor_desc = create_desc_shape_and_origin_shape_range(input_shape,
                                                                ge::DT_FLOAT16, ge::FORMAT_ND,
                                                                input_shape,
                                                                ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("x", tensor_desc);
    auto begin_dtype = ge::DT_INT32;
    if (sizeof(T) == sizeof(int64_t)) {
      begin_dtype = ge::DT_INT64;
    }

    if (!begin.empty()) {
      ge::Tensor constTensorBegin;
      ge::TensorDesc constDescBegin(ge::Shape({static_cast<int64_t>(begin.size())}), ge::FORMAT_ND, begin_dtype);
      constDescBegin.SetOriginShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      constDescBegin.SetSize(begin.size() * sizeof(T));
      constTensorBegin.SetTensorDesc(constDescBegin);
      constTensorBegin.SetData((uint8_t*)begin.data(), begin.size() * sizeof(T));
      auto input_begin = ge::op::Constant().set_attr_value(constTensorBegin);
      op.set_input_begin(input_begin);
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      descBegin.SetOriginShape(ge::Shape({static_cast<int64_t>(begin.size())}));
      op.UpdateInputDesc("begin", descBegin);
    } else {
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({0}));
      descBegin.SetOriginShape(ge::Shape({0}));
      op.UpdateInputDesc("begin", descBegin);
    }

    if (!end.empty()) {
      ge::Tensor constTensorEnd;
      ge::TensorDesc constDescEnd(ge::Shape({static_cast<int64_t>(end.size())}), ge::FORMAT_ND, begin_dtype);
      constDescEnd.SetShape(ge::Shape({static_cast<int64_t>(end.size())}));
      constDescEnd.SetOriginShape(ge::Shape({static_cast<int64_t>(end.size())}));
      constDescEnd.SetSize(end.size() * sizeof(T));
      constTensorEnd.SetTensorDesc(constDescEnd);
      constTensorEnd.SetData((uint8_t*)end.data(), end.size() * sizeof(T));
      auto input_size = ge::op::Constant().set_attr_value(constTensorEnd);
      op.set_input_end(input_size);
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({static_cast<int64_t>(end.size())}));
      descEnd.SetOriginShape(ge::Shape({static_cast<int64_t>(end.size())}));
      op.UpdateInputDesc("end", descEnd);
    } else {
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({0}));
      descEnd.SetOriginShape(ge::Shape({0}));
      op.UpdateInputDesc("end", descEnd);
    }

    if (has_strides) {
      if (!strides.empty()) {
        ge::Tensor constTensorStride;
        ge::TensorDesc constDescStride(ge::Shape({static_cast<int64_t>(strides.size())}), ge::FORMAT_ND, begin_dtype);
        constDescStride.SetShape(ge::Shape({static_cast<int64_t>(strides.size())}));
        constDescStride.SetOriginShape(ge::Shape({static_cast<int64_t>(strides.size())}));
        constDescStride.SetSize(strides.size() * sizeof(T));
        constTensorStride.SetTensorDesc(constDescStride);
        constTensorStride.SetData((uint8_t*)strides.data(), strides.size() * sizeof(T));
        auto input_size = ge::op::Constant().set_attr_value(constTensorStride);
        op.set_input_strides(input_size);
        auto descStride = op.GetInputDesc("strides");
        descStride.SetDataType(begin_dtype);
        descStride.SetShape(ge::Shape({static_cast<int64_t>(strides.size())}));;
        descStride.SetOriginShape(ge::Shape({static_cast<int64_t>(strides.size())}));
        op.UpdateInputDesc("strides", descStride);
      } else {
        auto descStride = op.GetInputDesc("strides");
        descStride.SetDataType(begin_dtype);
        descStride.SetShape(ge::Shape({0}));;
        descStride.SetOriginShape(ge::Shape({0}));
        op.UpdateInputDesc("strides", descStride);
      }
    }

    if (has_axes) {
      if (!axes.empty()) {
        ge::Tensor constTensorAxes;
        ge::TensorDesc constDescAxes(ge::Shape({static_cast<int64_t>(axes.size())}), ge::FORMAT_ND, begin_dtype);
        constDescAxes.SetShape(ge::Shape({static_cast<int64_t>(axes.size())}));
        constDescAxes.SetOriginShape(ge::Shape({static_cast<int64_t>(axes.size())}));
        constDescAxes.SetSize(axes.size() * sizeof(T));
        constTensorAxes.SetTensorDesc(constDescAxes);
        constTensorAxes.SetData((uint8_t*)axes.data(), axes.size() * sizeof(T));
        auto input_size = ge::op::Constant().set_attr_value(constTensorAxes);
        op.set_input_axes(input_size);
        auto descAxes = op.GetInputDesc("axes");
        descAxes.SetDataType(begin_dtype);
        descAxes.SetShape(ge::Shape({static_cast<int64_t>(axes.size())}));;
        descAxes.SetOriginShape(ge::Shape({static_cast<int64_t>(axes.size())}));
        op.UpdateInputDesc("axes", descAxes);
      } else {
        auto descAxes = op.GetInputDesc("axes");
        descAxes.SetDataType(begin_dtype);
        descAxes.SetShape(ge::Shape({0}));;
        descAxes.SetOriginShape(ge::Shape({0}));
        op.UpdateInputDesc("axes", descAxes);
      }
    }

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
    output_shape = output_desc.GetShape().GetDims();
    EXPECT_EQ(output_desc.GetShapeRange(output_range), ge::GRAPH_SUCCESS);
  }

  template<typename T>
  void test_dynamic_scalar(const vector<int64_t> &input_shape,
            const vector<T> &begin,
            const vector<T> &end,
            const vector<T> &strides,
            const vector<T> &axes,
            const bool has_strides,
            const bool has_axes,
            const vector<std::pair<int64_t, int64_t>> &shape_range,
            vector<int64_t> &output_shape,
            vector<std::pair<int64_t, int64_t>> &output_range) {
    ge::op::StridedSliceV2 op;
    auto tensor_desc = create_desc_shape_and_origin_shape_range(input_shape,
                                                                ge::DT_FLOAT16, ge::FORMAT_ND,
                                                                input_shape,
                                                                ge::FORMAT_ND, shape_range);
    op.UpdateInputDesc("x", tensor_desc);
    auto begin_dtype = ge::DT_INT32;
    if (sizeof(T) == sizeof(int64_t)) {
      begin_dtype = ge::DT_INT64;
    }

    if (!begin.empty()) {
      ge::Tensor constTensorBegin;
      ge::TensorDesc constDescBegin(ge::Shape({0}), ge::FORMAT_ND, begin_dtype);
      constDescBegin.SetOriginShape(ge::Shape({0}));
      constDescBegin.SetSize(begin.size() * sizeof(T));
      constTensorBegin.SetTensorDesc(constDescBegin);
      constTensorBegin.SetData((uint8_t*)begin.data(), begin.size() * sizeof(T));
      auto input_begin = ge::op::Constant().set_attr_value(constTensorBegin);
      op.set_input_begin(input_begin);
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({0}));
      descBegin.SetOriginShape(ge::Shape({0}));
      op.UpdateInputDesc("begin", descBegin);
    } else {
      auto descBegin = op.GetInputDesc("begin");
      descBegin.SetDataType(begin_dtype);
      descBegin.SetShape(ge::Shape({-1}));
      descBegin.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("begin", descBegin);
    }

    if (!end.empty()) {
      ge::Tensor constTensorEnd;
      ge::TensorDesc constDescEnd(ge::Shape({0}), ge::FORMAT_ND, begin_dtype);
      constDescEnd.SetShape(ge::Shape({0}));
      constDescEnd.SetOriginShape(ge::Shape({0}));
      constDescEnd.SetSize(end.size() * sizeof(T));
      constTensorEnd.SetTensorDesc(constDescEnd);
      constTensorEnd.SetData((uint8_t*)end.data(), end.size() * sizeof(T));
      auto input_size = ge::op::Constant().set_attr_value(constTensorEnd);
      op.set_input_end(input_size);
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({0}));
      descEnd.SetOriginShape(ge::Shape({0}));
      op.UpdateInputDesc("end", descEnd);
    } else {
      auto descEnd = op.GetInputDesc("end");
      descEnd.SetDataType(begin_dtype);
      descEnd.SetShape(ge::Shape({-1}));
      descEnd.SetOriginShape(ge::Shape({-1}));
      op.UpdateInputDesc("end", descEnd);
    }

    if (has_strides) {
      if (!strides.empty()) {
        ge::Tensor constTensorStride;
        ge::TensorDesc constDescStride(ge::Shape({0}), ge::FORMAT_ND, begin_dtype);
        constDescStride.SetShape(ge::Shape({0}));
        constDescStride.SetOriginShape(ge::Shape({0}));
        constDescStride.SetSize(strides.size() * sizeof(T));
        constTensorStride.SetTensorDesc(constDescStride);
        constTensorStride.SetData((uint8_t*)strides.data(), strides.size() * sizeof(T));
        auto input_size = ge::op::Constant().set_attr_value(constTensorStride);
        op.set_input_strides(input_size);
        auto descStride = op.GetInputDesc("strides");
        descStride.SetDataType(begin_dtype);
        descStride.SetShape(ge::Shape({0}));;
        descStride.SetOriginShape(ge::Shape({0}));;
        op.UpdateInputDesc("strides", descStride);
      } else {
        auto descStride = op.GetInputDesc("strides");
        descStride.SetDataType(begin_dtype);
        descStride.SetShape(ge::Shape({-1}));;
        descStride.SetOriginShape(ge::Shape({-1}));
        op.UpdateInputDesc("strides", descStride);
      }
    }

    if (has_axes) {
      if (!axes.empty()) {
        ge::Tensor constTensorAxes;
        ge::TensorDesc constDescAxes(ge::Shape({0}), ge::FORMAT_ND, begin_dtype);
        constDescAxes.SetShape(ge::Shape({0}));
        constDescAxes.SetOriginShape(ge::Shape({0}));
        constDescAxes.SetSize(axes.size() * sizeof(T));
        constTensorAxes.SetTensorDesc(constDescAxes);
        constTensorAxes.SetData((uint8_t*)axes.data(), axes.size() * sizeof(T));
        auto input_size = ge::op::Constant().set_attr_value(constTensorAxes);
        op.set_input_axes(input_size);
        auto descAxes = op.GetInputDesc("axes");
        descAxes.SetDataType(begin_dtype);
        descAxes.SetShape(ge::Shape({0}));
        descAxes.SetOriginShape(ge::Shape({0}));
        op.UpdateInputDesc("axes", descAxes);
      } else {
        auto descAxes = op.GetInputDesc("axes");
        descAxes.SetDataType(begin_dtype);
        descAxes.SetShape(ge::Shape({-1}));;
        descAxes.SetOriginShape(ge::Shape({-1}));
        op.UpdateInputDesc("axes", descAxes);
      }
    }

    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
    auto output_desc = op.GetOutputDescByName("y");
    EXPECT_EQ(output_desc.GetDataType(), ge::DT_FLOAT16);
    output_shape = output_desc.GetShape().GetDims();
    EXPECT_EQ(output_desc.GetShapeRange(output_range), ge::GRAPH_SUCCESS);
  }
};

//main case for strided_slice_v2
TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_head) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({9, 10, 11, 12},
                {},
                {8, 7},
                {1, 1},
                {0, 1},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, 11, 12};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, 8}, {0, 7}, {11, 11}, {12, 12}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

//main case for strided_slice_v2
TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_tail) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({9, 10, 11, 12},
                {0, 0},
                {8, 7},
                {1, 1},
                {2, 3},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {9, 10, 8, 7};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_no_all) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({9, 10, 11, 12},
                {},
                {},
                {},
                {},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_begin_len_neg) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({-1, -1, -1},
                {-3, -3, -3},
                {-6, -6, -6},
                {-1, -1, -1},
                {0, 1, 2},
                true,
                true,
                {{2, 100}, {4, 100}, {6, 100}},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, 3},{2, 3},{3, 3}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_no_stride_no_end) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int32_t>({9, 10, 11, 12} ,
                {},
                {8, 7},
                {},
                {},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_zero_input) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({0},
                {-3, -3, -3},
                {-6, -6, -6},
                {-1, -1, -1},
                {0, 1, 2},
                true,
                true,
                {{2, 100}, {4, 100}, {6, 100}},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {0};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_net1) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({-1, 1, -1},
                {},
                {9223372},
                {1},
                {1},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, -1}, {0, 1}, {0, -1}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_normal_case1) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int32_t>({20, 10, 5} ,
                {0, 3},
                {10, 5},
                {1, 1},
                {1, 2},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {20, 10, 2};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_normal_case2) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int32_t>({20, 10, 5} ,
                {0, 0},
                {20, 7},
                {},
                {},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_normal_case3) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int64_t>({20, 10, 5} ,
                {0, -9223372036854775807},
                {20, 9223372036854775807},
                {},
                {},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_normal_case4) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int64_t>({1, 33, 256} ,
                {1},
                {9223372036854775807},
                {1},
                {1},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {1, 32, 256};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_normal_case5) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int64_t>({1, 33, 256} ,
                {1},
                {100},
                {1},
                {1},
                false,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {1, 32, 256};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_normal_case6) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int64_t>({1, -1, 256} ,
                {1},
                {9223372036854775807},
                {1},
                {1},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {1, -1, 256};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{1, 1}, {0, -1}, {256, 256}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_neg_axis) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_static<int64_t>({22, 33, 256} ,
                {3},
                {20},
                {2},
                {-2},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {22, 9, 256};
  EXPECT_EQ(output_shape, expected_output_shape);
}

static ge::Operator BuildGraph4InferAxisType(const std::initializer_list<int64_t>& dims, const ge::Format& format,
                                             const ge::DataType& dataType, const std::vector<int32_t>& axes_list) {
  auto test_op = op::StridedSliceV2("StridedSliceV2");
  TENSOR_INPUT_WITH_SHAPE(test_op, x, dims, dataType, format, {});
  // TENSOR_INPUT_WITH_SHAPE(test_op, begin, {0}, DT_INT32, format, {});
  // TENSOR_INPUT_WITH_SHAPE(test_op, end, {0}, DT_INT32, format, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, axes, {static_cast<int64_t>(axes_list.size())}, DT_INT32, FORMAT_ND,
                                          axes_list);
  test_op.InferShapeAndType();
  return test_op;
}

TEST_F(strided_slice_v2, infer_axis_type_with_axes_value) {
  auto op = BuildGraph4InferAxisType({3, 5, 16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16, {0, 1});
  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("StridedSliceV2");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {ge::AxisTypeInfoBuilder()
                                                    .AxisType(ge::AxisType::ELEMENTWISE)
                                                    .AddInputCutInfo({0, {2}})
                                                    .AddOutputCutInfo({0, {2}})
                                                    .Build(),
                                                ge::AxisTypeInfoBuilder()
                                                    .AxisType(ge::AxisType::ELEMENTWISE)
                                                    .AddInputCutInfo({0, {3}})
                                                    .AddOutputCutInfo({0, {3}})
                                                    .Build()};

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(strided_slice_v2, infer_axis_type_without_axes_value) {
  auto op = BuildGraph4InferAxisType({3, 5, 16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16, {});
  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("StridedSliceV2");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_with_noconst_end) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic<int32_t>({1, 1, 2048, 128},
                {},
                {},
                {},
                {},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_with_scalsr_no_const_begin) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic_scalar<int32_t>({-1, -1, -1},
                {},
                {9223372},
                {},
                {1},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_with_scalar_no_const_end) {
  std::vector<int64_t> output_shape;
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  test_dynamic_scalar<int32_t>({-1, -1, -1},
                {0},
                {},
                {},
                {1},
                true,
                true,
                {},
                output_shape, output_shape_range);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<int64_t> expected_output_shape = {-1};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {
      {1, 36},
  };
  test<int32_t>({-1}, {0}, {36}, {0}, {1}, 0, 0, 0, 0, 0, {{1, 100}},
                output_shape, output_shape_range, output_shape_runtime2);
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape2_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<int64_t> expected_output_shape = {0, -1, -1, -1, 128, 2};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {
      {0, 0}, {1, 1}, {1, 36}, {1, 36}, {128, 128}, {2, 2}
  };
  test<int32_t>({16, -1, -1, -1, 128, 2}, {0, 0}, {0, 1}, {0, 1}, {1, 1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 36}, {1, 36}, {1, 36}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape3_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({16, 76, 76, 3, 128, 2}, {0, 0}, {0, 1}, {0, 1}, {1, 1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {0, 1, 76, 3, 128, 2};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape4_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({-1, 13, 13, 3, 2}, {0, 0}, {0, 1}, {0, 1}, {1, 1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {-1, 1, 13, 3, 2};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, 0}, {1, 1}, {13, 13}, {3, 3}, {2, 2}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape5_all_neg) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({-1, -1, -1, -1, -1}, {0, 0}, {0, 1}, {0, 1}, {1, 1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, 0}, {1, 1}, {1, 76}, {1, 76}, {1, 128}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape6_none) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({16, 76, 76, 3, 128, 2}, {0}, {16}, {}, {}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {16, 76, 76, 3, 128, 2};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_00) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({-1, -1, -1}, {6, 6, 6}, {3, 3, 3}, {0, 1, 2}, {-1, -1, -1}, 0, 0, 0, 0, 0, {{2, 100}, {6, 100}, {7, 100}},
                output_shape, output_shape_range, output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, 3}, {2, 3}, {3, 3}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_01) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({-1, -1, -1}, {-3, -3, -3}, {-6, -6, -6}, {0, 1, 2}, {-1, -1, -1}, 0, 0, 0, 0, 0, {{2, 100}, {4, 100}, {6, 100}},
                output_shape, output_shape_range, output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {{0, 3}, {2, 3}, {3, 3}};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape_range_10) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({-1, -1, -1}, {4, 5, 6}, {6, 8, 9}, {0, 1, 2}, {1, 2, 1}, 0b101, 0b011, 0, 0, 0,
                {
                    {2, 100},
                    {2, 100},
                    {36, 76},
                },
                output_shape, output_shape_range, output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = {-1, -1, -1};
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {
      {0, 2},
      {0, 2},
      {3, 3},
  };
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape7_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({16, 76, 76, 3, 128, 2}, {-1, -2, 76, 3}, {16, 76, 0, 0}, {0, 1, 2, 3}, {1, 1, -1, -1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = { 1, 2, 75, 2, 128, 2 };
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape8_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({16, 76, 76, 3, 128, 2}, {-1, -2, -3, 0}, {16, 76, 76, 2}, {0, 1, 2, 3}, {1, 1, 1, 1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = { 1, 2, 3, 2, 128, 2 };
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape9_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({16, 76, 76, 3, 128, 2}, {-1, -2, 76, 2}, {0, 0, 0, 0}, {0, 1, 2, 3}, {-1, -1, -1, -1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = { 15, 74, 75, 2, 128, 2 };
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}

TEST_F(strided_slice_v2, strided_slice_v2_infer_shape10_fp16) {
  std::vector<int64_t> output_shape;
  std::vector<int64_t> output_shape_runtime2;
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  test<int32_t>({16, 76, 76, 3, 128, 2}, {16, 76, 76, 2}, {-16, -77, -100, -2}, {0, 1, 2, 3}, {-1, -1, -1, -1}, 0, 0, 0, 0, 0,
                {{2, 100}, {2, 100}, {1, 76}, {1, 76}, {1, 128}, {1, 36}}, output_shape, output_shape_range,
                output_shape_runtime2);

  std::vector<int64_t> expected_output_shape = { 15, 76, 76, 1, 128, 2 };
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range = {};
  EXPECT_EQ(output_shape, expected_output_shape);
  EXPECT_EQ(output_shape_range, expected_shape_range);
  EXPECT_EQ(output_shape_runtime2, expected_output_shape);
}