/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_my_apply_adam_w.cpp
 * \brief MyApplyAdamW op_api unit tests
 */

#include <gtest/gtest.h>
#include "op_api/op_def_registry.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "my_apply_adam_w.h"

using namespace l0op;
using namespace op;

class MyApplyAdamWOpApiTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyApplyAdamWOpApiTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyApplyAdamWOpApiTest TearDown" << std::endl;
    }
};

// L2-001: lr <= 0 异常测试
TEST_F(MyApplyAdamWOpApiTest, test_lr_zero)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    ASSERT_NE(var, nullptr);
    ASSERT_NE(m, nullptr);
    ASSERT_NE(v, nullptr);
    ASSERT_NE(grad, nullptr);
    
    // lr = 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.0f, 0.9f, 0.999f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-002: lr < 0 异常测试
TEST_F(MyApplyAdamWOpApiTest, test_lr_negative)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // lr < 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, -0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-003: beta1 超范围 (beta1 = 1.0)
TEST_F(MyApplyAdamWOpApiTest, test_beta1_one)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // beta1 = 1.0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 1.0f, 0.999f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-004: beta1 超范围 (beta1 < 0)
TEST_F(MyApplyAdamWOpApiTest, test_beta1_negative)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // beta1 < 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, -0.1f, 0.999f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-005: beta2 超范围 (beta2 = 1.0)
TEST_F(MyApplyAdamWOpApiTest, test_beta2_one)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // beta2 = 1.0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 1.0f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-006: beta2 超范围 (beta2 < 0)
TEST_F(MyApplyAdamWOpApiTest, test_beta2_negative)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // beta2 < 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, -0.1f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-007: epsilon <= 0
TEST_F(MyApplyAdamWOpApiTest, test_epsilon_zero)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // epsilon = 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 0.999f, 0.0f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-008: epsilon < 0
TEST_F(MyApplyAdamWOpApiTest, test_epsilon_negative)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // epsilon < 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 0.999f, -1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-009: weight_decay < 0
TEST_F(MyApplyAdamWOpApiTest, test_weight_decay_negative)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // weight_decay < 0, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 0.999f, 1e-8f, -0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-010: var 与 m shape 不一致
TEST_F(MyApplyAdamWOpApiTest, test_shape_mismatch_var_m)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({2048}, DataType::DT_FLOAT);  // 不同 shape
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // shape 不一致, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// L2-014: var 与 m dtype 不一致
TEST_F(MyApplyAdamWOpApiTest, test_dtype_mismatch_var_m)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT16);  // 不同 dtype
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // dtype 不一致, 应该返回 nullptr
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, executor.get());
    EXPECT_EQ(result, nullptr);
}

// 正常参数测试
TEST_F(MyApplyAdamWOpApiTest, test_normal_params)
{
    auto executor = MakeOpExecutor();
    ASSERT_NE(executor, nullptr);
    
    aclTensor* var = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* m = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* v = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    aclTensor* grad = executor->CreateTensor({1024}, DataType::DT_FLOAT);
    
    // 正常参数, 应该返回有效指针
    auto result = MyApplyAdamW(var, m, v, grad, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, executor.get());
    // 注意: 在单元测试环境中，可能无法真正执行算子，所以这里只检查返回值非空
    // 在实际 NPU 环境中，还需要验证计算结果的正确性
    EXPECT_NE(result, nullptr);
}