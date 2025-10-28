/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "op_proto_test_util.h"
#include "elewise_calculation_ops.h"
#include "array_ops.h"
#include "common/utils/ut_op_common.h"
class InvertPermutation : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "InvertPermutation SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "InvertPermutation TearDown" << std::endl;
  }
};

TEST_F(InvertPermutation, InvertPermutation_infer_shape) {
  ge::op::InvertPermutation op;
  std::vector<std::pair<int64_t,int64_t>> shape_range = {{2, 2}};
  auto tensor_desc1 = create_desc_shape_range({2},
                                             ge::DT_INT64, ge::FORMAT_ND,
                                             {2},
                                             ge::FORMAT_ND, shape_range);

  op.UpdateInputDesc("x", tensor_desc1);

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}

TEST_F(InvertPermutation, InvertPermutation_infer_shape_failed) {
  ge::op::InvertPermutation op;
  std::vector<std::pair<int64_t,int64_t>> shape_range = {{2, 2}};
  auto tensor_desc1 = create_desc_shape_range({},
                                             ge::DT_INT64, ge::FORMAT_ND,
                                             {},
                                             ge::FORMAT_ND, shape_range);

  op.UpdateInputDesc("x", tensor_desc1);

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_FAILED);
}

TEST_F(InvertPermutation, InvertPermutation_infer_shape1) {
  ge::op::InvertPermutation op;
  op.UpdateInputDesc("x", create_desc({5}, ge::DT_INT32));
  Runtime2TestParam param;
  EXPECT_EQ(InferShapeTest(op, param), ge::GRAPH_SUCCESS);
  std::vector<int64_t> expect_y_shape = {5};
  auto y_desc = op.GetOutputDescByName("y");
  EXPECT_EQ(y_desc.GetShape().GetDims(), expect_y_shape);
}