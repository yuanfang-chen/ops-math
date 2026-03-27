/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * 本文件用于对齐 ops-math/tests/ut/op_api 的 ReduceAny 提交面。
 */
#include <vector>

#include "gtest/gtest.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

#include "math/reduce_any/op_api/aclnn_any.h"

using namespace std;

class ReduceAnyAclnnUt : public testing::Test {
 protected:
  static void SetUpTestCase() { cout << "ReduceAnyAclnnUt SetUp" << endl; }
  static void TearDownTestCase() { cout << "ReduceAnyAclnnUt TearDown" << endl; }
};

TEST_F(ReduceAnyAclnnUt, case_empty_input) {
  auto tensor_desc = TensorDesc({2, 0, 4, 5}, ACL_BOOL, ACL_FORMAT_ND);
  auto dim_desc = IntArrayDesc(vector<int64_t>{0, 1, 2, 3});
  auto out_tensor_desc = TensorDesc({1, 1}, ACL_BOOL, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(out_tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus ret = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(ReduceAnyAclnnUt, case_empty_dim) {
  auto tensor_desc = TensorDesc({2, 0, 3}, ACL_BOOL, ACL_FORMAT_ND);
  auto dim_desc = IntArrayDesc(vector<int64_t>{});
  auto out_tensor_desc = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(out_tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus ret = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(ReduceAnyAclnnUt, case_invalid_dtype) {
  auto tensor_desc = TensorDesc({2, 2, 4, 5}, ACL_INT16, ACL_FORMAT_ND);
  auto dim_desc = IntArrayDesc(vector<int64_t>{0, 1, 2, 3});
  auto out_tensor_desc = TensorDesc({1, 1}, ACL_INT16, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(out_tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus ret = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(ReduceAnyAclnnUt, case_invalid_shape) {
  auto tensor_desc = TensorDesc({2, 2, 4, 5}, ACL_BOOL, ACL_FORMAT_ND);
  auto dim_desc = IntArrayDesc(vector<int64_t>{0, 1, 2, 3});
  auto out_tensor_desc = TensorDesc({1, 2}, ACL_BOOL, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(out_tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus ret = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(ReduceAnyAclnnUt, case_null_ptr) {
  auto tensor_desc = TensorDesc({2, 2, 4, 5}, ACL_BOOL, ACL_FORMAT_ND);
  auto dim_desc = IntArrayDesc(vector<int64_t>{0, 1, 2, 3});
  auto out_tensor_desc = TensorDesc({1, 2}, ACL_BOOL, ACL_FORMAT_ND);

  auto ut_output_null = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(nullptr));
  uint64_t workspace_size = 0;
  aclnnStatus ret_output_null = ut_output_null.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret_output_null, ACLNN_ERR_PARAM_NULLPTR);

  auto ut_input_null = OP_API_UT(aclnnAny, INPUT(nullptr, dim_desc, false), OUTPUT(out_tensor_desc));
  aclnnStatus ret_input_null = ut_input_null.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret_input_null, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(ReduceAnyAclnnUt, case_non_contiguous) {
  auto tensor_desc = TensorDesc({4, 5}, ACL_BOOL, ACL_FORMAT_NCHW, {1, 4}, 0, {5, 4});
  auto dim_desc = IntArrayDesc(vector<int64_t>{0, 1});
  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(out_tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus ret = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret, ACL_SUCCESS);
}

TEST_F(ReduceAnyAclnnUt, case_dim_out_of_range) {
  auto tensor_desc = TensorDesc({2, 3, 5}, ACL_BOOL, ACL_FORMAT_ND);
  auto dim_desc = IntArrayDesc(vector<int64_t>{3});
  auto out_tensor_desc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
  auto ut = OP_API_UT(aclnnAny, INPUT(tensor_desc, dim_desc, false), OUTPUT(out_tensor_desc));

  uint64_t workspace_size = 0;
  aclnnStatus ret = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}
