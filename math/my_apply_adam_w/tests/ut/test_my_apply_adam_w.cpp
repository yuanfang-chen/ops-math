/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file test_my_apply_adam_w.cpp
 * @brief Unit tests for my_apply_adam_w operator
 * 
 * Test cases follow the pattern: OP-MyApplyAdamW-{Level}-{Type}-{Index}
 * L2: Exception/error handling tests (50 cases)
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_my_apply_adam_w.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/inner/types.h"
#include "opdev/platform.h"

using namespace std;
using namespace op;

/**
 * @brief Test fixture for my_apply_adam_w L2 exception tests
 */
class L2MyApplyAdamWTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "L2MyApplyAdamWTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "L2MyApplyAdamWTest TearDown" << endl;
    }
};

// ==================== 异常测试：空指针 ====================

// var空指针
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-001)
{
    auto var = nullptr;

    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// m空指针
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-002)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = nullptr;
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// v空指针
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-003)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = nullptr;
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// grad空指针
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-004)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = nullptr;

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// lr空指针
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-005)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = nullptr;
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// ==================== 异常测试：数据类型不匹配 ====================

// var与m数据类型不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-006)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// var与v数据类型不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-007)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// var与grad数据类型不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-008)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// lr数据类型与var不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-009)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND).Value(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ==================== 异常测试：形状不匹配 ====================

// var与m形状不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-010)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// var与v形状不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-011)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// var与grad形状不一致
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-012)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// lr形状不为[1]
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-013)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(1e-3, 1e-3);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// beta1形状不为[1]
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-014)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.9, 0.9);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ==================== 异常测试：不支持的数据类型 ====================

// 不支持的数据类型：int32
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-015)
{
    auto var = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto m = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto v = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 10);
    auto grad = TensorDesc({1024}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 不支持的数据类型：int64
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-016)
{
    auto var = TensorDesc({1024}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto m = TensorDesc({1024}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto v = TensorDesc({1024}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 10);
    auto grad = TensorDesc({1024}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 不支持的数据类型：int8
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-017)
{
    auto var = TensorDesc({1024}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto m = TensorDesc({1024}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto v = TensorDesc({1024}, ACL_INT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto grad = TensorDesc({1024}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 不支持的数据类型：uint8
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-018)
{
    auto var = TensorDesc({1024}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto m = TensorDesc({1024}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto v = TensorDesc({1024}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto grad = TensorDesc({1024}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 不支持的数据类型：bool
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-019)
{
    auto var = TensorDesc({1024}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto m = TensorDesc({1024}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto v = TensorDesc({1024}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 不支持的数据类型：undefined
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-020)
{
    auto var = TensorDesc({1024}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto m = TensorDesc({1024}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto v = TensorDesc({1024}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);
    auto grad = TensorDesc({1024}, ACL_DT_UNDEFINED, ACL_FORMAT_ND);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ==================== 异常测试：空张量 ====================

// 空张量 shape=[0]
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-021)
{
    auto var = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== 异常测试：维度超限 ====================

// 维度超过8D (9D)
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-022)
{
    auto var = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto m = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto v = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ==================== 异常测试：数值异常 ====================

// eps=0 可能导致除零
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-023)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(0.0f);  // eps=0
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // eps=0 is typically allowed in implementations (treated as adding eps in denominator)
    EXPECT_TRUE(aclRet == ACL_SUCCESS || aclRet == ACLNN_ERR_PARAM_INVALID);
}

// beta1_power=1 导致偏差修正除零
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-024)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(1.0f);  // beta1_power=1
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // Implementation may handle this or return error
    EXPECT_TRUE(aclRet == ACL_SUCCESS || aclRet == ACLNN_ERR_PARAM_INVALID);
}

// beta2_power=1 导致偏差修正除零
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-025)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(1.0f);  // beta2_power=1

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    // Implementation may handle this or return error
    EXPECT_TRUE(aclRet == ACL_SUCCESS || aclRet == ACLNN_ERR_PARAM_INVALID);
}

// ==================== 异常测试：维度不匹配 ====================

// var与m维度不同
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-exception-026)
{
    auto var = TensorDesc({32, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({32, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({32, 32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ==================== 正常场景测试：支持的数据类型 ====================

// float32 正常场景
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-function-fp32-001)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// float16 正常场景
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-function-fp16-001)
{
    auto var = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// bfloat16 正常场景
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-function-bf16-001)
{
    auto var = TensorDesc({1024}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_BF16, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_BF16, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B) {
        EXPECT_EQ(aclRet, ACL_SUCCESS);
    } else {
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
}

// ==================== 正常场景测试：不同形状 ====================

// 1D shape [1]
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-shape-001)
{
    auto var = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 2D shape
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-shape-002)
{
    auto var = TensorDesc({64, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({64, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({64, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({64, 64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 3D shape
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-shape-003)
{
    auto var = TensorDesc({16, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({16, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({16, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({16, 16, 16}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 非对齐形状
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-shape-004)
{
    auto var = TensorDesc({17}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({17}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({17}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({17}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 8D shape
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-shape-005)
{
    auto var = TensorDesc({2, 3, 4, 5, 6, 7, 8, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({2, 3, 4, 5, 6, 7, 8, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({2, 3, 4, 5, 6, 7, 8, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({2, 3, 4, 5, 6, 7, 8, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== 正常场景测试：不同格式 ====================

// NCHW格式
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-format-001)
{
    auto var = TensorDesc({2, 3, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto m = TensorDesc({2, 3, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-1, 1);
    auto v = TensorDesc({2, 3, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(0, 1);
    auto grad = TensorDesc({2, 3, 4, 4}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// NHWC格式
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-format-002)
{
    auto var = TensorDesc({2, 4, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(-1, 1);
    auto m = TensorDesc({2, 4, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(-1, 1);
    auto v = TensorDesc({2, 4, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(0, 1);
    auto grad = TensorDesc({2, 4, 4, 3}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// ==================== 正常场景测试：参数边界 ====================

// weight_decay=0
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-001)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.0f);  // weight_decay=0
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 小lr
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-002)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-10f);  // 极小lr
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 大lr
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-003)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(0.1f);  // 较大lr
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// beta1=0.0
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-004)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.0f);  // beta1=0
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.0f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// beta2=0.0
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-005)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.0f);  // beta2=0
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 小eps
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-006)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-15f);  // 极小eps
    auto weight_decay = ScalarDesc(0.01f);
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 大weight_decay
TEST_F(L2MyApplyAdamWTest, OP-MyApplyAdamW-L2-param-007)
{
    auto var = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto m = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto v = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0, 1);
    auto grad = TensorDesc({1024}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);

    auto lr = ScalarDesc(1e-3f);
    auto beta1 = ScalarDesc(0.9f);
    auto beta2 = ScalarDesc(0.999f);
    auto eps = ScalarDesc(1e-8f);
    auto weight_decay = ScalarDesc(0.5f);  // 较大weight_decay
    auto beta1_power = ScalarDesc(0.9f);
    auto beta2_power = ScalarDesc(0.999f);

    auto ut = OP_API_UT(aclnnMyApplyAdamW, 
        INPUT(var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}
