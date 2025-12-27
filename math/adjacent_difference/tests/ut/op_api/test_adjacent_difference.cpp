/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/adjacent_difference.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_adjacent_difference_test : public testing::Test {
 protected:
  static void SetUpTestCase() { cout << "adjacent_difference_test SetUp" << endl; }

  static void TearDownTestCase() { cout << "adjacent_difference_test TearDown" << endl; }
};

TEST_F(l2_adjacent_difference_test, adjacent_difference_10_float_nd) {
  // input tensor
  const vector<int64_t>& xShape = {10};
  aclDataType xDtype = ACL_FLOAT;
  aclFormat xFormat = ACL_FORMAT_ND;
  // output dtype
  aclDataType yDtype = ACL_FLOAT;

  auto xTensorDesc = TensorDesc(xShape, xDtype, xFormat).ValueRange(0, 100);
  auto yTensorDesc = TensorDesc(xShape, yDtype, xFormat).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(l0op::AdjacentDifference, INPUT(xTensorDesc), OUTPUT(yTensorDesc));
  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adjacent_difference_test, adjacent_difference_5_10_float16_nd) {
  // input tensor
  const vector<int64_t>& xShape = {5, 10};
  aclDataType xDtype = ACL_FLOAT16;
  aclFormat xFormat = ACL_FORMAT_ND;
  // output dtype
  aclDataType yDtype = ACL_FLOAT16;

  auto xTensorDesc = TensorDesc(xShape, xDtype, xFormat).ValueRange(0, 100);
  auto yTensorDesc = TensorDesc(xShape, yDtype, xFormat).Precision(0.001, 0.001);

  auto ut = OP_API_UT(l0op::AdjacentDifference, INPUT(xTensorDesc), OUTPUT(yTensorDesc));
  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adjacent_difference_test, adjacent_difference_20_int32_nd) {
  // input tensor
  const vector<int64_t>& xShape = {20};
  aclDataType xDtype = ACL_INT32;
  aclFormat xFormat = ACL_FORMAT_ND;
  // output dtype
  aclDataType yDtype = ACL_INT32;

  auto xTensorDesc = TensorDesc(xShape, xDtype, xFormat).ValueRange(0, 100);
  auto yTensorDesc = TensorDesc(xShape, yDtype, xFormat).Precision(0, 0);

  auto ut = OP_API_UT(l0op::AdjacentDifference, INPUT(xTensorDesc), OUTPUT(yTensorDesc));
  uint64_t workspaceSize = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(aclRet, ACL_SUCCESS);
}
