/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../op_api/aclnn_reduce_sum_without_none.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include <iostream>

using namespace std;

class debug_test : public testing::Test {
protected:
  static void SetUpTestCase() {cout << "debug_test SetUp" << endl;}
  static void TearDownTestCase() {cout << "debug_test TearDown" << endl;}
};

// 测试 2D 输入，axis=1，keep_dims=false
TEST_F(debug_test, test_2d_axis1) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{1});
  bool keep_dims = false;

  cout << "Input shape: " << selfDesc.ToString() << endl;
  cout << "Output shape: " << outDesc.ToString() << endl;
  cout << "Dims: {1}" << endl;
  cout << "Keep_dims: false" << endl;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  cout << "Result: " << getWorkspaceResult << endl;
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
