/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "op_proto_test_util.h"
#include "selection_ops.h"
#include "array_ops.h"
#include "common/utils/ut_op_common.h"
#include "graph_dsl/graph_dsl.h"
#include "util/util.h"

using namespace ut_util;

// ----------------TopK-------------------
class TopKV2ProtoTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "TopKV2 Proto Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "TopKV2 Proto Test TearDown" << std::endl;
  }
};

TEST_F(TopKV2ProtoTest, topkv2_verify_test) {
  ge::op::TopKV2 op;
  op.UpdateInputDesc("x", create_desc({1, 16}, ge::DT_FLOAT16));
  op.UpdateInputDesc("k", create_desc({1}, ge::DT_INT32));
  op.SetAttr("sorted", true);
  op.SetAttr("dim", -1);
  op.SetAttr("largest", true);
  op.SetAttr("indices_dtype", 3);

  auto status = op.InferShapeAndType();
  EXPECT_EQ(status, ge::GRAPH_SUCCESS);
}

TEST_F(TopKV2ProtoTest, sort_infer_Dtype_for_index_int64_fail_test) {
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("TopKV2"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("TopKV2")->infer_datatype;

  if (infer_shape_func != nullptr) {
    ge::DataType x = ge::DT_FLOAT16;
    ge::DataType k = ge::DT_INT32;
    ge::DataType y = ge::DT_FLOAT16;
    ge::DataType y_ref = ge::DT_INT64;
    ge::DataType indicesDtype = ge::DT_FLOAT16;
    auto context_holder = gert::InferDataTypeContextFaker()
      .NodeIoNum(2, 2)
      .IrInstanceNum({1, 1})
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeAttrs({
        {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
        {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
        {"largest", ge::AnyValue::CreateFrom<bool>(true)},
        {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(indicesDtype)}
        })
      .InputDataTypes({&x})
      .InputDataTypes({&k})
      .OutputDataTypes({&y})
      .OutputDataTypes({&y_ref})
      .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_FAILED);

  }
}

TEST_F(TopKV2ProtoTest, sort_infer_Dtype_for_index_int64_test) {
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("TopKV2"), nullptr);
  auto infer_shape_func = gert::OpImplRegistry::GetInstance().GetOpImpl("TopKV2")->infer_datatype;

  if (infer_shape_func != nullptr) {
    ge::DataType x = ge::DT_FLOAT16;
    ge::DataType k = ge::DT_INT32;
    ge::DataType y = ge::DT_FLOAT16;
    ge::DataType y_ref = ge::DT_INT64;
    ge::DataType indicesDtype = ge::DT_INT64;
    auto context_holder = gert::InferDataTypeContextFaker()
      .NodeIoNum(2, 2)
      .IrInstanceNum({1, 1})
      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
      .NodeAttrs({
        {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
        {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
        {"largest", ge::AnyValue::CreateFrom<bool>(true)},
        {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(indicesDtype)}
        })
      .InputDataTypes({&x})
      .InputDataTypes({&k})
      .OutputDataTypes({&y})
      .OutputDataTypes({&y_ref})
      .Build();
    auto context = context_holder.GetContext<gert::InferDataTypeContext>();
    EXPECT_EQ(infer_shape_func(context), ge::GRAPH_SUCCESS);

  }
}

static ge::Operator BuildGraph4InferAxisType(const initializer_list<int64_t>& x_shape0, const ge::DataType& dtype,
                                             const bool sorted, const int64_t dim, const bool largest,
                                             const vector<int32_t>& k_value, const int64_t indicesDtype) {
  auto test_op = op::TopKV2("TopKV2");

  TENSOR_INPUT_WITH_SHAPE(test_op, x, x_shape0, dtype, ge::FORMAT_ND, {});
  vector<int64_t> k_shape = {1};
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(test_op, k, k_shape, ge::DT_INT32, ge::FORMAT_ND, k_value);

  test_op.SetAttr("sorted", sorted);
  test_op.SetAttr("dim", dim);
  test_op.SetAttr("largest", largest);
  test_op.SetAttr("indices_dtype", indicesDtype);

  auto ret = test_op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);

  return test_op;
}

TEST_F(TopKV2ProtoTest, infer_axis_type_test_01) {
  auto op1 = BuildGraph4InferAxisType({7, 32768}, ge::DT_FLOAT16, true, -1, true, {6}, 3);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("TopKV2");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .AddOutputCutInfo({1, {0}})
      .Build()
  };
}

TEST_F(TopKV2ProtoTest, infer_axis_type_test_02) {
  auto op1 = BuildGraph4InferAxisType({7, 100, 100}, ge::DT_FLOAT16, true, 1, true, {6}, 9);

  ge::InferAxisTypeInfoFunc infer_func = GetInferAxisTypeFunc("TopKV2");
  EXPECT_NE(infer_func, nullptr);

  std::vector<ge::AxisTypeInfo> infos;
  const uint32_t infer_axis_ret = static_cast<uint32_t>(infer_func(op1, infos));
  EXPECT_EQ(infer_axis_ret, ge::GRAPH_SUCCESS);

  std::vector<ge::AxisTypeInfo> expect_infos = {
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {0}})
      .AddOutputCutInfo({0, {0}})
      .AddOutputCutInfo({1, {0}})
      .Build(),
    ge::AxisTypeInfoBuilder()
      .AxisType(ge::AxisType::ELEMENTWISE)
      .AddInputCutInfo({0, {2}})
      .AddOutputCutInfo({0, {2}})
      .AddOutputCutInfo({1, {2}})
      .Build()
  };
}
