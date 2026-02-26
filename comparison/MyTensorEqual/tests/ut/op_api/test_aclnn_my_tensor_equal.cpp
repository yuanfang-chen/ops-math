/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_my_tensor_equal.cpp
 * \brief UT test for MyTensorEqual operator
 */
#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "comparison/MyTensorEqual/op_api/aclnn_my_tensor_equal.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_my_tensor_equal_test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    cout << "my_tensor_equal_test SetUp" << endl;
  }

  static void TearDownTestCase() {
    cout << "my_tensor_equal_test TearDown" << endl;
  }
};

// L2-exception-001: 异常-空指针self
TEST_F(l2_my_tensor_equal_test, test_nullptr_self) {
  auto tensor_other = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(nullptr, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// L2-exception-002: 异常-空指针other
TEST_F(l2_my_tensor_equal_test, test_nullptr_other) {
  auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, nullptr), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// L2-exception-003: 异常-维度超限（超过8维）
TEST_F(l2_my_tensor_equal_test, test_dim_exceed_limit) {
  auto tensor_self = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// L2-exception-004: 异常-输出shape错误（不是[1]）
TEST_F(l2_my_tensor_equal_test, test_out_shape_not_one) {
  auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({2}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true, true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// L2-exception-005: 异常-输出类型错误（不是BOOL）
TEST_F(l2_my_tensor_equal_test, test_out_dtype_not_bool) {
  auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND)
                           .Value(vector<float>{1.0});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// L2-exception-006: 异常-输入类型不匹配（self和other类型不同）
TEST_F(l2_my_tensor_equal_test, test_dtype_mismatch) {
  auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// L0-function-001: 正常场景-FLOAT类型相等
TEST_F(l2_my_tensor_equal_test, test_normal_float_equal) {
  auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-002: 正常场景-FLOAT16类型
TEST_F(l2_my_tensor_equal_test, test_normal_float16) {
  auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-003: 正常场景-INT32类型
TEST_F(l2_my_tensor_equal_test, test_normal_int32) {
  auto tensor_self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-004: 正常场景-Shape不同
TEST_F(l2_my_tensor_equal_test, test_different_shape) {
  auto tensor_self = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{false});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-005: 正常场景-空Tensor
TEST_F(l2_my_tensor_equal_test, test_empty_tensor) {
  auto tensor_self = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

  auto tensor_other = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-006: 正常场景-INT8类型
TEST_F(l2_my_tensor_equal_test, test_normal_int8) {
  auto tensor_self = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-007: 正常场景-BOOL类型
TEST_F(l2_my_tensor_equal_test, test_normal_bool) {
  auto tensor_self = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND)
                         .ValueRange(0, 1);

  auto tensor_other = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND)
                         .ValueRange(0, 1);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L0-function-008: 正常场景-BF16类型
TEST_F(l2_my_tensor_equal_test, test_normal_bf16) {
  auto tensor_self = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// ===================== Phase 2: 边界条件测试 =====================

// L1-boundary-001: 边界-单元素相等
TEST_F(l2_my_tensor_equal_test, test_single_element_equal) {
  auto tensor_self = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND)
                         .Value(vector<float>{3.14});

  auto tensor_other = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND)
                         .Value(vector<float>{3.14});

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-boundary-002: 边界-8维Tensor
TEST_F(l2_my_tensor_equal_test, test_8dim_tensor) {
  auto tensor_self = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-boundary-003: 边界-大Tensor
TEST_F(l2_my_tensor_equal_test, test_large_tensor) {
  auto tensor_self = TensorDesc({1024, 1024}, ACL_FLOAT16, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto tensor_other = TensorDesc({1024, 1024}, ACL_FLOAT16, ACL_FORMAT_ND)
                         .ValueRange(-10, 10);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-boundary-004: 边界-INT64类型
TEST_F(l2_my_tensor_equal_test, test_normal_int64) {
  auto tensor_self = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND)
                         .ValueRange(-100000, 100000);

  auto tensor_other = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND)
                         .ValueRange(-100000, 100000);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-function-INT16类型
TEST_F(l2_my_tensor_equal_test, test_normal_int16) {
  auto tensor_self = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND)
                         .ValueRange(-1000, 1000);

  auto tensor_other = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND)
                         .ValueRange(-1000, 1000);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-function-UINT16类型
TEST_F(l2_my_tensor_equal_test, test_normal_uint16) {
  auto tensor_self = TensorDesc({2, 3}, ACL_UINT16, ACL_FORMAT_ND)
                         .ValueRange(0, 1000);

  auto tensor_other = TensorDesc({2, 3}, ACL_UINT16, ACL_FORMAT_ND)
                         .ValueRange(0, 1000);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-function-UINT32类型
TEST_F(l2_my_tensor_equal_test, test_normal_uint32) {
  auto tensor_self = TensorDesc({2, 3}, ACL_UINT32, ACL_FORMAT_ND)
                         .ValueRange(0, 10000);

  auto tensor_other = TensorDesc({2, 3}, ACL_UINT32, ACL_FORMAT_ND)
                         .ValueRange(0, 10000);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-function-UINT8类型
TEST_F(l2_my_tensor_equal_test, test_normal_uint8) {
  auto tensor_self = TensorDesc({2, 3}, ACL_UINT8, ACL_FORMAT_ND)
                         .ValueRange(0, 100);

  auto tensor_other = TensorDesc({2, 3}, ACL_UINT8, ACL_FORMAT_ND)
                         .ValueRange(0, 100);

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-precision-FP16全0
TEST_F(l2_my_tensor_equal_test, test_fp16_all_zeros) {
  auto tensor_self = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND)
                         .Value(vector<float>(64, 0.0f));

  auto tensor_other = TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND)
                         .Value(vector<float>(64, 0.0f));

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// L1-precision-FP32全0
TEST_F(l2_my_tensor_equal_test, test_fp32_all_zeros) {
  auto tensor_self = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND)
                         .Value(vector<float>(64, 0.0f));

  auto tensor_other = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND)
                         .Value(vector<float>(64, 0.0f));

  auto out_tensor_desc = TensorDesc({1}, ACL_BOOL, ACL_FORMAT_ND)
                           .Value(vector<bool>{true});

  auto ut = OP_API_UT(aclnnMyTensorEqual, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}
