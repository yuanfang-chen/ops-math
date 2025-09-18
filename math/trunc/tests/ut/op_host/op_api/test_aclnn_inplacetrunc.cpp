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

#include "level2/aclnn_trunc.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;
using namespace std;

class l2_inplacetrunc_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Inplace Trunc Test Setup" << std::endl; }
    static void TearDownTestCase() { std::cout << "Inplace Trunc Test TearDown" << std::endl; }
};


TEST_F(l2_inplacetrunc_test, case_shape1D)
{
    auto tensor_desc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_inplacetrunc_test, case_shape_2D)
{
    auto tensor_desc = TensorDesc({3,3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_inplacetrunc_test, case_shape_3D)
{
    auto tensor_desc = TensorDesc({3,3,3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_inplacetrunc_test, case_shape_4D)
{
    auto tensor_desc = TensorDesc({3,3,3,3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_inplacetrunc_test, case_shape_5D)
{
    auto tensor_desc = TensorDesc({3,3,3,3,3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_inplacetrunc_test, case_shape_8D)
{
    auto tensor_desc = TensorDesc({3,3,3,3,3,3,3,3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2)
        .Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    // SAMPLE: precision simulate
    ut.TestPrecision();
}

TEST_F(l2_inplacetrunc_test, case_invalid_shape_9D)
{
    auto tensor_desc = TensorDesc({3,3,3,3,3,3,3,3,3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto ut = OP_API_UT(aclnnInplaceTrunc, INPUT(tensor_desc), OUTPUT());
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
