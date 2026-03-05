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

using namespace std;

class l2_reduce_sum_without_none_test : public testing::Test {
protected:
  static void SetUpTestCase() {cout << "l2_reduce_sum_without_none_test SetUp" << endl;}
  static void TearDownTestCase() {cout << "l2_reduce_sum_without_none_test TearDown" << endl;}
};

// 正常路径：1D 输入
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_1d) {
  auto selfDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);  // 标量输出
  auto dims = IntArrayDesc(vector<int64_t>{0});
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径：2D 输入
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_2d) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{1});
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径：3D 输入
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_3d) {
  auto selfDesc = TensorDesc({5, 10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({5, 10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{2});
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径：空 dims（归约所有维度）
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_empty_dims) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);  // 标量输出
  auto dims = IntArrayDesc(vector<int64_t>{});  // 空 dims
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径：keep_dims=true
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_keep_dims) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({10, 1}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{1});
  bool keep_dims = true;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径：负索引
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_negative_index) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{-1});  // 负索引
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 异常路径：self 为空指针
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_nullptr_self) {
  auto outDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{1});
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(nullptr, dims, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_NE(getWorkspaceResult, ACLNN_SUCCESS);
}

// 异常路径：dims 为空指针
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_nullptr_dims) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, nullptr, keep_dims), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_NE(getWorkspaceResult, ACLNN_SUCCESS);
}

// 异常路径：out 为空指针
TEST_F(l2_reduce_sum_without_none_test, l2_reduce_sum_without_none_test_nullptr_out) {
  auto selfDesc = TensorDesc({10, 20}, ACL_FLOAT, ACL_FORMAT_ND);
  auto dims = IntArrayDesc(vector<int64_t>{1});
  bool keep_dims = false;

  auto ut = OP_API_UT(aclnnReduceSumWithoutNone, INPUT(selfDesc, dims, keep_dims), OUTPUT(nullptr));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_NE(getWorkspaceResult, ACLNN_SUCCESS);
}
