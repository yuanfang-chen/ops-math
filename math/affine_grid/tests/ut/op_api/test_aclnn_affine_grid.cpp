/**
* Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
* http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"
#include "math/affine_grid/op_host/op_api/aclnn_affine_grid.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_affine_grid_test : public testing::Test {
protected:
  static void SetUpTestCase() { std::cout << "affine_grid_test SetUp" << std::endl; }

  static void TearDownTestCase() { std::cout << "affine_grid_test TearDown" << std::endl; }
};

TEST_F(l2_affine_grid_test, case_nullptr) {
  auto tensor_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 1, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 3, 4, 2}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(nullptr, size_desc, true), OUTPUT(out));
  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

  auto ut1 = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, nullptr, true), OUTPUT(out));
  aclRet = ut1.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

  auto ut2 = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(nullptr));
  aclRet = ut2.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_affine_grid_test, case_null_tensor) {
  auto tensor_desc = TensorDesc({0, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {0, 1, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({0, 3, 4, 2}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_affine_grid_test, case_size4_float_nd) {
  auto tensor_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 1, 2, 3};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// CPU不支持float16类型，注释精度对比
TEST_F(l2_affine_grid_test, case_size4_float16_nd) {
  auto tensor_desc = TensorDesc({1, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 1, 2, 3};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  // ut.TestPrecision();
}

TEST_F(l2_affine_grid_test, case_value_range) {
  auto tensor_desc = TensorDesc({2, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
  vector<int64_t> size = {2, 1, 2, 3};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({2, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, false), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

TEST_F(l2_affine_grid_test, case_size5_float_nd) {
  auto tensor_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 2, 2, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

// CPU不支持float16类型，注释精度对比
TEST_F(l2_affine_grid_test, case_size5_float16_nd) {
  auto tensor_desc = TensorDesc({1, 3, 4}, ACL_FLOAT16, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 2, 2, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 4, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  // ut.TestPrecision();
}

TEST_F(l2_affine_grid_test, case_error_dtype) {
  auto tensor_desc = TensorDesc({1, 3, 4}, ACL_INT32, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 2, 2, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 4, 3}, ACL_INT32, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_affine_grid_test, case_diff_dtype) {
  auto tensor_desc = TensorDesc({1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 2, 2, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 4, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_affine_grid_test, case_not_contiguous) {
  auto tensor_desc = TensorDesc({3, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND, {12, 1, 3}, 0, {3, 4, 3});
  vector<int64_t> size = {3, 2, 2, 3, 4};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({3, 2, 3, 4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACL_SUCCESS);

  ut.TestPrecision();
}

TEST_F(l2_affine_grid_test, case_error_dim) {
  auto tensor_desc = TensorDesc({1, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 1, 2, 3};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_affine_grid_test, case_error_shape) {
  auto tensor_desc = TensorDesc({1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 1, 2, 3};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_affine_grid_test, case_error_out_shape) {
  auto tensor_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
  vector<int64_t> size = {1, 1, 2, 3};
  auto size_desc = IntArrayDesc(size);
  auto out = TensorDesc({1, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

  auto ut = OP_API_UT(aclnnAffineGrid, INPUT(tensor_desc, size_desc, true), OUTPUT(out));

  uint64_t workspace_size = 0;
  aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
  EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

