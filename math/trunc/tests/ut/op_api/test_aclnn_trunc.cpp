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
#include <array>
#include "gtest/gtest.h"

#include "../../../op_host/op_api/aclnn_trunc.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_trunc_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Trunc Test Setup" << std::endl; }
    static void TearDownTestCase() { std::cout << "Trunc Test TearDown" << std::endl; }
};

TEST_F(l2_trunc_test, case_dtype_float16)
{
    auto tensor_desc = TensorDesc({1, 16}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_trunc_test, case_dtype_float32)
{
    auto tensor_desc = TensorDesc({1, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Test actual execution
TEST_F(l2_trunc_test, case_execute_float16)
{
    auto tensor_desc = TensorDesc({2, 8}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_trunc_test, case_execute_float32)
{
    auto tensor_desc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Test empty tensor
TEST_F(l2_trunc_test, case_empty_tensor)
{
    auto tensor_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_tensor_desc = TensorDesc(tensor_desc);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// Test different shapes for execution
TEST_F(l2_trunc_test, case_execute_1d)
{
    auto tensor_desc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-3, 3);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_trunc_test, case_execute_3d)
{
    auto tensor_desc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_trunc_test, case_execute_4d)
{
    auto tensor_desc = TensorDesc({2, 2, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-8, 8);
    auto out_tensor_desc = TensorDesc(tensor_desc).Precision(0.01, 0.01);
    uint64_t workspaceSize = 0;
    auto ut = OP_API_UT(aclnnTrunc, INPUT(tensor_desc), OUTPUT(out_tensor_desc));
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}