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
 
 /** 
 *
 * @file test_Greater_proto.cpp
 *
 * @brief
 *
 * @version 1.0
 *
 */

#include <iostream>
#include <gtest/gtest.h>
#include "op_proto_test_util.h"
#include "elewise_calculation_ops.h"
#include "array_ops.h"
#include "util/util.h"
#include "graph_dsl/graph_dsl.h"

using namespace ge;

class GreaterTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "GreaterTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "GreaterTest TearDown" << std::endl;
  }
};

TEST_F(GreaterTest, Greater_infer_shape_fp16) {
  ge::op::Greater op;
  std::vector<std::pair<int64_t,int64_t>> shape_range = {{2, 100}};
  auto tensor_desc = create_desc_shape_range({-1},
                                             ge::DT_FLOAT16, ge::FORMAT_ND,
                                             {64},
                                             ge::FORMAT_ND, shape_range);
  op.UpdateInputDesc("x1", tensor_desc);
  op.UpdateInputDesc("x2", tensor_desc);

  auto status = op.VerifyAllAttr(true);
  EXPECT_EQ(status, ge::GRAPH_SUCCESS); 
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDesc("y");
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<int64_t> expected_output_shape = {-1};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  EXPECT_EQ(output_desc.GetDataType(), ge::DT_BOOL);
  std::vector<std::pair<int64_t,int64_t>> output_shape_range;
  EXPECT_EQ(output_desc.GetShapeRange(output_shape_range), ge::GRAPH_SUCCESS);
  std::vector<std::pair<int64_t,int64_t>> expected_shape_range = {
      {2, 100},
  };
  EXPECT_EQ(output_shape_range, expected_shape_range);
}

TEST_F(GreaterTest, VerifyGreater_001) {
  ge::op::Greater op;
  op.UpdateInputDesc("x1", create_desc({4, 3, 2}, ge::DT_FLOAT));
  op.UpdateInputDesc("x2", create_desc({4, 3, 2}, ge::DT_FLOAT16));

  auto status = op.VerifyAllAttr(true);
  EXPECT_EQ(status, ge::GRAPH_FAILED);
}

static ge::Operator BuildGraph4InferAxisType(const std::initializer_list<int64_t>& dims0,
                                             const ge::Format& format0,
                                             const ge::DataType& dataType0,
                                             const std::initializer_list<int64_t>& dims1,
                                             const ge::Format& format1,
                                             const ge::DataType& dataType1) {
  COMPUTE_GRAPH(g1, "Greater_infer_axis_type_ut_test_graph") {
    CHAIN(NODE(OP(Greater))->NODE(NetOutput()));

    CHAIN(NODE(OP(Data, "data0").TensorDesc(format0, dataType0, dims0))->EDGE(0, 0)->NODE("Greater"));
    CHAIN(NODE(OP(Data, "data1").TensorDesc(format1, dataType1, dims1))->EDGE(0, 1)->NODE("Greater"));
  };
  InferShapeAndType4GraphInProtoUT(g1);

  auto node1 = g1->FindNode("Greater");
  EXPECT_NE(node1, nullptr);
  return ge::OpDescUtils::CreateOperatorFromNode(node1);
}

TEST_F(GreaterTest, infer_axis_type_with_input_is_scalar) {
  auto op1 = BuildGraph4InferAxisType({}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(GreaterTest, infer_axis_type_with_input_has_unknown_rank) {
  auto op1 = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {-2, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(GreaterTest, infer_axis_type_with_input_dim_num_equals_1) {
  auto op1 = BuildGraph4InferAxisType({}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {16, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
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

TEST_F(GreaterTest, infer_axis_type_with_input_dim_num_equals_1_and_unknown_dim) {
  auto op1 = BuildGraph4InferAxisType({16, }, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {-1, }, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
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

TEST_F(GreaterTest, infer_axis_type_with_input_dim_num_great_than_1) {
  auto op1 = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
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

TEST_F(GreaterTest, infer_axis_type_with_input_dim_num_great_than_1_and_unknown_dim) {
  auto op1 = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {-1, -1}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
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

TEST_F(GreaterTest, infer_axis_type_with_dimension_need_right_aligned) {
  auto op1 = BuildGraph4InferAxisType({16, 1, 16}, ge::FORMAT_ND, ge::DT_FLOAT16,
                                      {16, -1}, ge::FORMAT_ND, ge::DT_FLOAT16);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Greater");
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
