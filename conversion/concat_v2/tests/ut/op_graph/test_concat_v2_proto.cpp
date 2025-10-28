/**
* This program is free software, you can redistribute it and/or modify it.
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
* BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
* the software repository for the full text of the License.
*/

#include <iostream>
#include <gtest/gtest.h>
#include "op_proto_test_util.h"
#include "array_ops.h"
#include "split_combination_ops.h"
#include "graph/debug/ge_attr_define.h"
#include "utils/op_desc_utils.h"
#include "utils/attr_utils.h"
#include "util/util.h"
#include "common/utils/ut_op_common.h"


using namespace ut_util;

class ConcatV2Test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ConcatV2Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ConcatV2Test TearDown" << std::endl;
  }
};

static ge::Operator BuildGraph4InferAxisType(const std::initializer_list<int64_t>& x_shape,
                                             const ge::DataType& x_dtpye,
                                             const vector<int32_t>& concat_dim_value,
                                             int64_t n) {
  ge::op::ConcatV2 op;
  op.create_dynamic_input_x(n);
  for (int i = 0; i < n; i++) {
     auto tensor_desc = create_desc(x_shape, x_dtpye);
     op.UpdateDynamicInputDesc("x", i, tensor_desc);
  }
  
  vector<int64_t> concat_dim_shape = {1};
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(op, concat_dim, concat_dim_shape, ge::DT_INT32, ge::FORMAT_ND,
                                          concat_dim_value);

  op.SetAttr("N", n);
  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  
  return op;
}

TEST_F(ConcatV2Test, infer_axis_type_test_01) {
  auto op = BuildGraph4InferAxisType({16, 4}, ge::DT_FLOAT16, {-1}, 4);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("ConcatV2");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddInputCutInfo({1, {0}})
      .AddInputCutInfo({2, {0}})
      .AddInputCutInfo({3, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}

TEST_F(ConcatV2Test, infer_axis_type_test_02) {
  auto op = BuildGraph4InferAxisType({16, 4, 16}, ge::DT_FLOAT16, {1}, 4);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("ConcatV2");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddInputCutInfo({1, {0}})
      .AddInputCutInfo({2, {0}})
      .AddInputCutInfo({3, {0}})
      .AddOutputCutInfo({0, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {2}})
      .AddInputCutInfo({1, {2}})
      .AddInputCutInfo({2, {2}})
      .AddInputCutInfo({3, {2}})
      .AddOutputCutInfo({0, {2}})
      .Build()
  };

  EXPECT_STREQ(AxisTypeInfoToString(infos).c_str(),
               AxisTypeInfoToString(expect_infos).c_str());
}
