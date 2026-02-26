/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_as_strided.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_as_strided_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "as_strided_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "as_strided_test TearDown" << endl;
    }
};

TEST_F(l2_as_strided_test, case_float32_basic)
{
    auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_float16_basic)
{
    auto self = TensorDesc({10}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_int32_basic)
{
    auto self = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_INT32, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_int64_basic)
{
    auto self = TensorDesc({10}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_INT64, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_2d_tensor)
{
    auto self = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({2, 3});
    auto stride = IntArrayDesc({4, 1});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_with_storage_offset)
{
    auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({3});
    auto stride = IntArrayDesc({1});
    auto storageOffset = IntArrayDesc({5});
    auto out = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_non_contiguous_input)
{
    auto self = TensorDesc({5, 2}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {2, 10}).ValueRange(-10, 10);
    auto size = IntArrayDesc({4, 2});
    auto stride = IntArrayDesc({2, 1});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_empty_tensor)
{
    auto self = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto size = IntArrayDesc({0});
    auto stride = IntArrayDesc({1});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_as_strided_test, case_bool_dtype)
{
    auto self = TensorDesc({10}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_uint8_dtype)
{
    auto self = TensorDesc({10}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_UINT8, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_nullptr_self)
{
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT((aclTensor*)nullptr, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_as_strided_test, case_nullptr_output)
{
    auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT((aclTensor*)nullptr));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_as_strided_test, case_invalid_size)
{
    auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({15});
    auto stride = IntArrayDesc({2});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_as_strided_test, case_3d_tensor)
{
    auto self = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({2, 2, 2});
    auto stride = IntArrayDesc({12, 4, 1});
    auto storageOffset = IntArrayDesc({0});
    auto out = TensorDesc({2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}

TEST_F(l2_as_strided_test, case_negative_stride)
{
    auto self = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto size = IntArrayDesc({5});
    auto stride = IntArrayDesc({-1});
    auto storageOffset = IntArrayDesc({9});
    auto out = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnAsStrided, INPUT(self, size, stride, storageOffset), OUTPUT(out));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    ut.TestPrecision();
}
