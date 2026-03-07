/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <vector>
#include "gtest/gtest.h"
#include "aclnn_div_no_nan.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_div_no_nan_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "DivNoNan Test Setup" << endl; }
    static void TearDownTestCase() { cout << "DivNoNan Test TearDown" << endl; }
};

// x1 nullptr
TEST_F(l2_div_no_nan_test, case_x1_nullptr)
{
    auto x2 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(nullptr), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

// x2 nullptr
TEST_F(l2_div_no_nan_test, case_x2_nullptr)
{
    auto x1 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(nullptr), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

// out nullptr
TEST_F(l2_div_no_nan_test, case_out_nullptr)
{
    auto x1 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(nullptr));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_NULLPTR);
}

// dtype mismatch between x1 and x2
TEST_F(l2_div_no_nan_test, case_dtype_mismatch_x1_x2)
{
    auto x1 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// out dtype mismatch
TEST_F(l2_div_no_nan_test, case_out_dtype_mismatch)
{
    auto x1 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// unsupported dtype double
TEST_F(l2_div_no_nan_test, case_unsupported_dtype)
{
    auto x1 = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto x2 = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// empty tensor
TEST_F(l2_div_no_nan_test, case_empty_tensor)
{
    auto x1 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// dtype float — precision test
TEST_F(l2_div_no_nan_test, case_dtype_float)
{
    auto x1 = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 10);
    auto x2 = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({4, 8}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
    ut.TestPrecision();
}

// dtype float16
TEST_F(l2_div_no_nan_test, case_dtype_float16)
{
    auto x1 = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 10);
    auto x2 = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// dtype bfloat16 (ascend910B)
TEST_F(l2_div_no_nan_test, ascend910B2_case_dtype_bfloat16)
{
    auto x1 = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 10);
    auto x2 = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({2, 4}, ACL_BF16, ACL_FORMAT_ND).Precision(0.01, 0.01);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// dtype int32
TEST_F(l2_div_no_nan_test, case_dtype_int32)
{
    auto x1 = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 20);
    auto x2 = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({2, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// dtype uint8
TEST_F(l2_div_no_nan_test, case_dtype_uint8)
{
    auto x1 = TensorDesc({2, 4}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(1, 20);
    auto x2 = TensorDesc({2, 4}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({2, 4}, ACL_UINT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// dtype int8
TEST_F(l2_div_no_nan_test, case_dtype_int8)
{
    auto x1 = TensorDesc({2, 4}, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 10);
    auto x2 = TensorDesc({2, 4}, ACL_INT8, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({2, 4}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}

// exceed max dim (9D)
TEST_F(l2_div_no_nan_test, case_exceed_max_dim)
{
    auto x1 = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_ERR_PARAM_INVALID);
}

// non-contiguous tensor
TEST_F(l2_div_no_nan_test, case_not_contiguous)
{
    auto x1 = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND, {1, 4}, 0, {3, 4}).ValueRange(1, 10);
    auto x2 = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1, 5);
    auto out = TensorDesc({4, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto ut = OP_API_UT(aclnnDivNoNan, INPUT(x1), INPUT(x2), OUTPUT(out));
    uint64_t ws = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&ws), ACLNN_SUCCESS);
}
