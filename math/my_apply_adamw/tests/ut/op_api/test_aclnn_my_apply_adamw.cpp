/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "math/my_apply_adamw/op_api/aclnn_my_apply_adamw.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

/**
 * @brief MyApplyAdamw算子单元测试Fixture
 * @details 测试aclnnMyApplyAdamw接口的各种场景，包括：
 *          1. 常规类型测试 (Float16, Float, BFloat16)
 *          2. 空指针边界测试
 *          3. 非法参数测试 (shape不匹配、参数范围)
 *          4. 多维tensor测试
 */
class l2_my_apply_adamw_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        cout << "l2_my_apply_adamw_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "l2_my_apply_adamw_test TearDown" << endl;
    }
};

/**
 * @brief case_1: Float32类型AdamW优化测试
 * @details 验证Float32类型输入输出时接口正常工作
 */
TEST_F(l2_my_apply_adamw_test, case_1)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

/**
 * @brief case_2: Float16类型AdamW优化测试
 * @details 验证Float16类型输入输出时接口正常工作
 */
TEST_F(l2_my_apply_adamw_test, case_2)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

/**
 * @brief case_3: BFloat16类型AdamW优化测试 (Ascend 910B)
 * @details 验证BFloat16类型输入输出时接口正常工作
 */
TEST_F(l2_my_apply_adamw_test, case_3)
{
    auto var = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_BF16, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

/**
 * @brief case_4: 不同shape的AdamW优化测试
 * @details 验证不同shape时接口正常工作
 */
TEST_F(l2_my_apply_adamw_test, case_4)
{
    auto var = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({1024, 4096}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.0001;
    double beta1 = 0.85;
    double beta2 = 0.99;
    double epsilon = 1e-7;
    double weightDecay = 0.001;
    int64_t step = 1000;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

/**
 * @brief case_5: var输入为空指针测试
 * @details 验证var输入为nullptr时返回ACLNN_ERR_PARAM_NULLPTR错误码
 */
TEST_F(l2_my_apply_adamw_test, case_5)
{
    auto grad = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(nullptr, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

/**
 * @brief case_6: grad输入为空指针测试
 * @details 验证grad输入为nullptr时返回ACLNN_ERR_PARAM_NULLPTR错误码
 */
TEST_F(l2_my_apply_adamw_test, case_6)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, nullptr, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

/**
 * @brief case_7: 输入输出shape不匹配测试
 * @details 验证输入输出shape不一致时返回ACLNN_ERR_PARAM_INVALID错误码
 */
TEST_F(l2_my_apply_adamw_test, case_7)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 256}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

/**
 * @brief case_8: 无效学习率测试
 * @details 验证学习率为负数时返回错误码
 */
TEST_F(l2_my_apply_adamw_test, case_8)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = -0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

/**
 * @brief case_9: 无效beta1测试
 * @details 验证beta1超出范围[0,1)时返回错误码
 */
TEST_F(l2_my_apply_adamw_test, case_9)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 1.5;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

/**
 * @brief case_10: 无效epsilon测试
 * @details 验证epsilon<=0时返回错误码
 */
TEST_F(l2_my_apply_adamw_test, case_10)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 0.0;
    double weightDecay = 0.01;
    int64_t step = 100;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

/**
 * @brief case_11: 无效step测试
 * @details 验证step<1时返回错误码
 */
TEST_F(l2_my_apply_adamw_test, case_11)
{
    auto var = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto grad = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvg = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSq = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto varOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);
    auto expAvgSqOut = TensorDesc({32, 128}, ACL_FLOAT, ACL_FORMAT_ND);

    double learningRate = 0.001;
    double beta1 = 0.9;
    double beta2 = 0.999;
    double epsilon = 1e-8;
    double weightDecay = 0.01;
    int64_t step = 0;

    auto ut = OP_API_UT(aclnnMyApplyAdamw, 
                        INPUT(var, grad, expAvg, expAvgSq, learningRate, beta1, beta2, epsilon, weightDecay, step),
                        OUTPUT(varOut, expAvgOut, expAvgSqOut));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}