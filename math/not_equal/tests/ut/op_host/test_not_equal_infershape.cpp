/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "op_proto_test_util.h"
#include "elewise_calculation_ops.h"
#include "common/utils/ut_op_common.h"
#include "array_ops.h"
#include "util/util.h"
#include "graph_dsl/graph_dsl.h"

using namespace ge;

class NotEqualTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "NotEqualTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "NotEqualTest TearDown" << std::endl;
  }
};

TEST_F(NotEqualTest, not_equal_infershape_diff_test_4) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({3, 4, 5, 6, 7}, ge::DT_INT32, ge::FORMAT_ND, {3, 4, 5, 6, 7}, ge::FORMAT_ND, {{3,3},{4,4},{5,5},{6,6},{7,7}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({-2}, ge::DT_INT32, ge::FORMAT_ND, {-2}, ge::FORMAT_ND, {{1,6},{4,7}}));
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {-2};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_5) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({-2}, ge::DT_INT32, ge::FORMAT_ND, {-2}, ge::FORMAT_ND, {{1,10}, {1,10},{2,6}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({10, -1}, ge::DT_INT32, ge::FORMAT_ND, {10, -1}, ge::FORMAT_ND, {{10,10}, {1,7}}));
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {-2};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  // std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {{1,10},{1,10},{1,7}};
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_6) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({3, 4, 5, 6, -1}, ge::DT_INT32, ge::FORMAT_ND, {3, 4, 5, 6, -1}, ge::FORMAT_ND, {{3,3},{4,4},{5,5},{6,6},{3,8}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({3, 4, 5, 6, 1}, ge::DT_INT32, ge::FORMAT_ND, {3, 4, 5, 6, 1}, ge::FORMAT_ND, {{3,3},{4,4},{5,5},{6,6},{1,1}}));
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {3, 4, 5, 6, -1};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {{3,3},{4,4},{5,5},{6,6},{3,8}};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_7) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({-2}, ge::DT_INT32, ge::FORMAT_ND, {-2}, ge::FORMAT_ND, {{1,10}, {2,7},{2,6}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({-2}, ge::DT_INT32, ge::FORMAT_ND, {-2}, ge::FORMAT_ND, {{2,7}, {1,7}}));
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {-2};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_8) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({-1,2}, ge::DT_INT32, ge::FORMAT_ND, {-1,2}, ge::FORMAT_ND, {{1,8}, {2,2}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({1}, ge::DT_INT32, ge::FORMAT_ND, {1}, ge::FORMAT_ND, {}));
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {-1,2};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {{1,8}, {2,2}};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
  EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
  auto output0_desc = op.GetOutputDesc(0);
  EXPECT_EQ(output0_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_9) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({-1}, ge::DT_INT32, ge::FORMAT_ND, {-1}, ge::FORMAT_ND, {{1,55}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({17, 2, 5, 1}, ge::DT_INT32, ge::FORMAT_ND, {17, 2, 5, 1}, ge::FORMAT_ND, {{17,17},{2,2},{5,5},{1,1}}));
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {17, 2, 5, -1};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {{17,17},{2,2},{5,5},{1,55}};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_10) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({-1}, ge::DT_INT32, ge::FORMAT_ND, {-1}, ge::FORMAT_ND, {{1,55}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({17, 2, 5, 1}, ge::DT_INT32, ge::FORMAT_ND, {17, 2, 5, 1}, ge::FORMAT_ND, {}));

  auto status = op.VerifyAllAttr(true);
  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {17, 2, 5, -1};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  std::vector<std::pair<int64_t, int64_t>> expected_output_shape_range = {{17,17},{2,2},{5,5},{1,55}};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range;
  output_desc.GetShapeRange(output_shape_range);
  EXPECT_EQ(output_shape_range, expected_output_shape_range);
}

TEST_F(NotEqualTest, not_equal_infershape_diff_test_11) {
  ge::op::NotEqual op;
  op.UpdateInputDesc("x1", create_desc_shape_range({-1}, ge::DT_FLOAT, ge::FORMAT_ND, {-1}, ge::FORMAT_ND, {{1,55}}));
  op.UpdateInputDesc("x2", create_desc_shape_range({17, 2, 5, 1}, ge::DT_INT32, ge::FORMAT_ND, {17, 2, 5, 1}, ge::FORMAT_ND, {}));

  auto status = op.VerifyAllAttr(true);
  EXPECT_EQ(status, ge::GRAPH_FAILED);
}

static ge::Operator BuildGraph4InferAxisType(const std::initializer_list<int64_t>& dims0,
                                             const ge::Format& format0,
                                             const ge::DataType& dataType0,
                                             const std::initializer_list<int64_t>& dims1,
                                             const ge::Format& format1,
                                             const ge::DataType& dataType1) {
  COMPUTE_GRAPH(g1, "NotEqual_infer_axis_type_ut_test_graph") {
    CHAIN(NODE(OP(NotEqual))->NODE(NetOutput()));

    CHAIN(NODE(OP(Data, "data0").TensorDesc(format0, dataType0, dims0))->EDGE(0, 0)->NODE("NotEqual"));
    CHAIN(NODE(OP(Data, "data1").TensorDesc(format1, dataType1, dims1))->EDGE(0, 1)->NODE("NotEqual"));
  };
  InferShapeAndType4GraphInProtoUT(g1);

  auto node1 = g1->FindNode("NotEqual");
  EXPECT_NE(node1, nullptr);
  return ge::OpDescUtils::CreateOperatorFromNode(node1);
}

TEST_F(NotEqualTest, infer_axis_type_with_input_is_scalar) {
  auto op1 = BuildGraph4InferAxisType({}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(NotEqualTest, infer_axis_type_with_input_has_unknown_rank) {
  auto op1 = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {-2, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(NotEqualTest, infer_axis_type_with_input_dim_num_equals_1) {
  auto op1 = BuildGraph4InferAxisType({}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {16, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(NotEqualTest, infer_axis_type_with_input_dim_num_equals_1_and_unknown_dim) {
  auto op1 = BuildGraph4InferAxisType({16, }, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {-1, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(NotEqualTest, infer_axis_type_with_input_dim_num_great_than_1) {
  auto op1 = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {1}})
      .AddInputCutInfo({1, {1}})
      .AddOutputCutInfo({0, {1}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(NotEqualTest, infer_axis_type_with_input_dim_num_great_than_1_and_unknown_dim) {
  auto op1 = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {-1, -1}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {1}})
      .AddInputCutInfo({1, {1}})
      .AddOutputCutInfo({0, {1}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(NotEqualTest, infer_axis_type_with_dimension_need_right_aligned) {
  auto op1 = BuildGraph4InferAxisType({16, 1, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {16, -1}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("NotEqual");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({1, {0}})
      .AddOutputCutInfo({0, {1}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {2}})
      .AddInputCutInfo({1, {1}})
      .AddOutputCutInfo({0, {2}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}
