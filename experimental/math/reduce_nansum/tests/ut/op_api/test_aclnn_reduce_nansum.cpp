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
 * \file test_aclnn_reduce_nansum.cpp
 * \brief
*/
#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "opdev/platform.h"
#include "../../../op_api/reduce_nansum.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class l2_reduce_nansum_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "l2_reduce_nansum_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "l2_reduce_nansum_test TearDown" << endl;
    }
};

TEST_F(l2_reduce_nansum_test, case_01_float_axes0_keepdim_true)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({0});
    auto outDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_02_float_axes1_keepdim_true)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({1});
    auto outDesc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_03_float_axes_all_keepdim_true)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({});
    auto outDesc = TensorDesc({1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_04_float16_axes0_keepdim_true)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Value(vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({0});
    auto outDesc = TensorDesc({1, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_05_bf16_axes1_keepdim_true)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND).Value(vector<double>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({1});
    auto outDesc = TensorDesc({2, 1}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_06_float_axes0_keepdim_false)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({0});
    auto outDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, false), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_07_float_axes1_keepdim_false)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({1});
    auto outDesc = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, false), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_08_float_axes_all_keepdim_false)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    auto dimDesc = IntArrayDesc({});
    auto outDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, false), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_09_float_with_nan_axes0)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1.0, NAN, 3.0, 4.0, 5.0, NAN});
    auto dimDesc = IntArrayDesc({0});
    auto outDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_reduce_nansum_test, case_10_float16_with_nan_axes1)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    auto selfDesc =
        TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Value(vector<double>{1.0, 2.0, NAN, 4.0, NAN, 6.0});
    auto dimDesc = IntArrayDesc({1});
    auto outDesc = TensorDesc({2, 1}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(l0op::ReduceNansum, INPUT(selfDesc, dimDesc, true), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
