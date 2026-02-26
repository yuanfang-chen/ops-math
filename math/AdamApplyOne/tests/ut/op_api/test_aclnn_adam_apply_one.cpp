/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "math/adam_apply_one/op_api/aclnn_adam_apply_one.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_adam_apply_one_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "adam_apply_one_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "adam_apply_one_test TearDown" << endl;
    }
};

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_fp32_basic)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc).Precision(0.0001, 0.0001);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc).Precision(0.0001, 0.0001);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_fp16_basic)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v_tensor_desc = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc).Precision(0.001, 0.001);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc).Precision(0.001, 0.001);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_multi_dim)
{
    auto m_tensor_desc = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v_tensor_desc = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grad_tensor_desc = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc).Precision(0.0001, 0.0001);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc).Precision(0.0001, 0.0001);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_nullptr_m)
{
    auto v_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m_out_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v_out_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT((aclTensor*)nullptr, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_nullptr_beta1)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m_out_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v_out_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, (aclScalar*)nullptr, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_dtype_mismatch)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v_tensor_desc = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc).Precision(0.0001, 0.0001);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc).Precision(0.001, 0.001);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_shape_mismatch)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v_tensor_desc = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc).Precision(0.0001, 0.0001);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc).Precision(0.0001, 0.0001);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_unsupported_dtype)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND);
    auto v_tensor_desc = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_empty_tensor)
{
    auto m_tensor_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v_tensor_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad_tensor_desc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m_out_tensor_desc = TensorDesc(m_tensor_desc);
    auto v_out_tensor_desc = TensorDesc(v_tensor_desc);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT(m_out_tensor_desc, v_out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_adam_apply_one_test, Ascend910B2_case_nullptr_output)
{
    auto m_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad_tensor_desc = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto beta1_scalar_desc = ScalarDesc(0.9f);
    auto beta2_scalar_desc = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnAdamApplyOne,
        INPUT(m_tensor_desc, v_tensor_desc, grad_tensor_desc, beta1_scalar_desc, beta2_scalar_desc),
        OUTPUT((aclTensor*)nullptr, (aclTensor*)nullptr));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}
