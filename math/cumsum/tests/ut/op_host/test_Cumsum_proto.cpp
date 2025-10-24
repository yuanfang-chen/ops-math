/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include <gtest/gtest.h>
#include <vector>
#include "array_ops.h"
#include "op_proto_test_util.h"
#include "selection_ops.h"
#include "common/utils/ut_op_common.h"
#include "graph/compute_graph.h"
#include "graph/graph.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/op_desc_utils.h"
#include "graph_dsl/graph_dsl.h"
#include "util/util.h"

using namespace ut_util;

class CumsumTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "CumsumTest Proto Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "CumsumTest Proto Test TearDown" << std::endl;
  }
};

static ge::Operator BuildGraph4InferAxisType(const vector<int64_t>& x_shape, const ge::Format& x_format,
                                             const ge::DataType& x_dtpye, const vector<int32_t>& axis_value) {
  auto test_op = op::Cumsum("Cumsum");

  TENSOR_INPUT_WITH_SHAPE(test_op, x, x_shape, x_dtpye, x_format, {});
  vector<int64_t> axis_shape = {1};
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, axis, axis_shape, ge::DT_INT32, ge::FORMAT_ND, axis_value);
  test_op.InferShapeAndType();
  return test_op;
}

TEST_F(CumsumTest, infer_axis_type_with_input_is_scala) {
  auto op = BuildGraph4InferAxisType({}, ge::FORMAT_ND, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);
  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(CumsumTest, infer_axis_type_with_input_has_unknown_rank) {
  auto op = BuildGraph4InferAxisType({-2, }, ge::FORMAT_ND, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  EXPECT_EQ(infos.size(), 0);
}

TEST_F(CumsumTest, infer_axis_type_with_input_dim_num_equals_1) {
  auto op = BuildGraph4InferAxisType({16, }, ge::FORMAT_ND, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {};

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(CumsumTest, infer_axis_type_with_input_dim_num_equals_2) {
  auto op = BuildGraph4InferAxisType({16, 16}, ge::FORMAT_ND, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(CumsumTest, infer_axis_type_with_input_dim_num_equals_3) {
  auto op = BuildGraph4InferAxisType({16, 16, 8}, ge::FORMAT_ND, ge::DT_FLOAT16, {-1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {1}})
      .AddOutputCutInfo({0, {1}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(CumsumTest, infer_axis_type_with_axis_equals_1) {
  auto op = BuildGraph4InferAxisType({16, 16, 8}, ge::FORMAT_ND, ge::DT_FLOAT16, {1});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {2}})
      .AddOutputCutInfo({0, {2}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(CumsumTest, infer_axis_type_with_axis_equals_2) {
  auto op = BuildGraph4InferAxisType({16, 16, 8, 9}, ge::FORMAT_ND, ge::DT_FLOAT16, {2});

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("Cumsum");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {1}})
      .AddOutputCutInfo({0, {1}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {3}})
      .AddOutputCutInfo({0, {3}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(), AxisTypeInfoToString(expect_infos).c_str());
}