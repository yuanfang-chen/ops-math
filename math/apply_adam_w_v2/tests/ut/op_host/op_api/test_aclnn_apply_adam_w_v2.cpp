/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#include <gtest/gtest.h>
#include "aclnn_apply_adam_w_v2.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

class TestAclnnApplyAdamWV2 : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化 ACL
        aclInit(nullptr);
    }

    void TearDown() override {
        // 清理 ACL
        aclFinalize();
    }
};

// 测试：参数非空检查
TEST_F(TestAclnnApplyAdamWV2, TestNullParams) {
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    // 测试 var 为 nullptr
    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
}

// 测试：数据类型不匹配
TEST_F(TestAclnnApplyAdamWV2, TestDataTypeMismatch) {
    // 创建 var (FP32)
    auto var = CreateTensor({1024}, DT_FLOAT);
    // 创建 m (FP16) - 数据类型不匹配
    auto m = CreateTensor({1024}, DT_FLOAT16);
    auto v = CreateTensor({1024}, DT_FLOAT);
    auto grad = CreateTensor({1024}, DT_FLOAT);
    auto lr = CreateTensor({1}, DT_FLOAT);
    auto beta1 = CreateTensor({1}, DT_FLOAT);
    auto beta2 = CreateTensor({1}, DT_FLOAT);
    auto eps = CreateTensor({1}, DT_FLOAT);
    auto weight_decay = CreateTensor({1}, DT_FLOAT);
    auto beta1_power = CreateTensor({1}, DT_FLOAT);
    auto beta2_power = CreateTensor({1}, DT_FLOAT);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：形状不匹配
TEST_F(TestAclnnApplyAdamWV2, TestShapeMismatch) {
    // 创建 var (shape=[1024])
    auto var = CreateTensor({1024}, DT_FLOAT);
    // 创建 m (shape=[512]) - 形状不匹配
    auto m = CreateTensor({512}, DT_FLOAT);
    auto v = CreateTensor({1024}, DT_FLOAT);
    auto grad = CreateTensor({1024}, DT_FLOAT);
    auto lr = CreateTensor({1}, DT_FLOAT);
    auto beta1 = CreateTensor({1}, DT_FLOAT);
    auto beta2 = CreateTensor({1}, DT_FLOAT);
    auto eps = CreateTensor({1}, DT_FLOAT);
    auto weight_decay = CreateTensor({1}, DT_FLOAT);
    auto beta1_power = CreateTensor({1}, DT_FLOAT);
    auto beta2_power = CreateTensor({1}, DT_FLOAT);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：标量参数形状错误
TEST_F(TestAclnnApplyAdamWV2, TestScalarShapeError) {
    auto var = CreateTensor({1024}, DT_FLOAT);
    auto m = CreateTensor({1024}, DT_FLOAT);
    auto v = CreateTensor({1024}, DT_FLOAT);
    auto grad = CreateTensor({1024}, DT_FLOAT);
    // lr 形状为 [2] 而不是 [1]
    auto lr = CreateTensor({2}, DT_FLOAT);
    auto beta1 = CreateTensor({1}, DT_FLOAT);
    auto beta2 = CreateTensor({1}, DT_FLOAT);
    auto eps = CreateTensor({1}, DT_FLOAT);
    auto weight_decay = CreateTensor({1}, DT_FLOAT);
    auto beta1_power = CreateTensor({1}, DT_FLOAT);
    auto beta2_power = CreateTensor({1}, DT_FLOAT);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：eps <= 0 应该失败
TEST_F(TestAclnnApplyAdamWV2, TestEpsZero) {
    auto var = CreateTensor({1024}, DT_FLOAT);
    auto m = CreateTensor({1024}, DT_FLOAT);
    auto v = CreateTensor({1024}, DT_FLOAT);
    auto grad = CreateTensor({1024}, DT_FLOAT);
    auto lr = CreateTensor({1}, DT_FLOAT, {1e-3f});
    auto beta1 = CreateTensor({1}, DT_FLOAT, {0.9f});
    auto beta2 = CreateTensor({1}, DT_FLOAT, {0.999f});
    // eps = 0，应该失败
    auto eps = CreateTensor({1}, DT_FLOAT, {0.0f});
    auto weight_decay = CreateTensor({1}, DT_FLOAT, {0.01f});
    auto beta1_power = CreateTensor({1}, DT_FLOAT, {0.9f});
    auto beta2_power = CreateTensor({1}, DT_FLOAT, {0.999f});

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：FP32 正常参数
TEST_F(TestAclnnApplyAdamWV2, TestFP32NormalParams) {
    auto var = CreateTensor({1024}, DT_FLOAT);
    auto m = CreateTensor({1024}, DT_FLOAT);
    auto v = CreateTensor({1024}, DT_FLOAT);
    auto grad = CreateTensor({1024}, DT_FLOAT);
    auto lr = CreateTensor({1}, DT_FLOAT, {1e-3f});
    auto beta1 = CreateTensor({1}, DT_FLOAT, {0.9f});
    auto beta2 = CreateTensor({1}, DT_FLOAT, {0.999f});
    auto eps = CreateTensor({1}, DT_FLOAT, {1e-8f});
    auto weight_decay = CreateTensor({1}, DT_FLOAT, {0.01f});
    auto beta1_power = CreateTensor({1}, DT_FLOAT, {0.9f});
    auto beta2_power = CreateTensor({1}, DT_FLOAT, {0.999f});

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_NE(executor, nullptr);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：FP16 正常参数
TEST_F(TestAclnnApplyAdamWV2, TestFP16NormalParams) {
    auto var = CreateTensor({1024}, DT_FLOAT16);
    auto m = CreateTensor({1024}, DT_FLOAT16);
    auto v = CreateTensor({1024}, DT_FLOAT16);
    auto grad = CreateTensor({1024}, DT_FLOAT16);
    auto lr = CreateTensor({1}, DT_FLOAT16, {1e-3f});
    auto beta1 = CreateTensor({1}, DT_FLOAT16, {0.9f});
    auto beta2 = CreateTensor({1}, DT_FLOAT16, {0.999f});
    auto eps = CreateTensor({1}, DT_FLOAT16, {1e-8f});
    auto weight_decay = CreateTensor({1}, DT_FLOAT16, {0.01f});
    auto beta1_power = CreateTensor({1}, DT_FLOAT16, {0.9f});
    auto beta2_power = CreateTensor({1}, DT_FLOAT16, {0.999f});

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_NE(executor, nullptr);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：BF16 正常参数
TEST_F(TestAclnnApplyAdamWV2, TestBF16NormalParams) {
    auto var = CreateTensor({1024}, DT_BF16);
    auto m = CreateTensor({1024}, DT_BF16);
    auto v = CreateTensor({1024}, DT_BF16);
    auto grad = CreateTensor({1024}, DT_BF16);
    auto lr = CreateTensor({1}, DT_BF16, {1e-3f});
    auto beta1 = CreateTensor({1}, DT_BF16, {0.9f});
    auto beta2 = CreateTensor({1}, DT_BF16, {0.999f});
    auto eps = CreateTensor({1}, DT_BF16, {1e-8f});
    auto weight_decay = CreateTensor({1}, DT_BF16, {0.01f});
    auto beta1_power = CreateTensor({1}, DT_BF16, {0.9f});
    auto beta2_power = CreateTensor({1}, DT_BF16, {0.999f});

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_NE(executor, nullptr);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}

// 测试：不支持的数据类型（INT32）
TEST_F(TestAclnnApplyAdamWV2, TestUnsupportedDataType) {
    auto var = CreateTensor({1024}, DT_INT32);
    auto m = CreateTensor({1024}, DT_INT32);
    auto v = CreateTensor({1024}, DT_INT32);
    auto grad = CreateTensor({1024}, DT_INT32);
    auto lr = CreateTensor({1}, DT_INT32);
    auto beta1 = CreateTensor({1}, DT_INT32);
    auto beta2 = CreateTensor({1}, DT_INT32);
    auto eps = CreateTensor({1}, DT_INT32);
    auto weight_decay = CreateTensor({1}, DT_INT32);
    auto beta1_power = CreateTensor({1}, DT_INT32);
    auto beta2_power = CreateTensor({1}, DT_INT32);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    auto ret = aclnnApplyAdamWV2GetWorkspaceSize(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay,
        beta1_power, beta2_power, &workspaceSize, &executor);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);

    if (executor != nullptr) {
        delete executor;
        executor = nullptr;
    }
}
