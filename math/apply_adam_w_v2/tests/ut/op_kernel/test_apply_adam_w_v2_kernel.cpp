/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2026. All rights reserved.
 */

#include <gtest/gtest.h>
#include "apply_adam_w_v2.h"
#include "apply_adam_w_v2_tiling_data.h"

using namespace AscendC;

class TestApplyAdamWV2Kernel : public ::testing::Test {
protected:
    void SetUp() override {
        // 初始化测试环境
    }

    void TearDown() override {
        // 清理测试环境
    }
};

// 测试：TilingData 结构体大小
TEST_F(TestApplyAdamWV2Kernel, TestTilingDataSize) {
    ApplyAdamWV2TilingData tilingData;
    tilingData.totalLength = 1024;
    tilingData.tileNum = 8;
    tilingData.lr = 1e-3f;
    tilingData.beta1 = 0.9f;
    tilingData.beta2 = 0.999f;
    tilingData.eps = 1e-8f;
    tilingData.weight_decay = 0.01f;
    tilingData.beta1_power = 0.9f;
    tilingData.beta2_power = 0.999f;

    EXPECT_EQ(tilingData.totalLength, 1024);
    EXPECT_EQ(tilingData.tileNum, 8);
    EXPECT_FLOAT_EQ(tilingData.lr, 1e-3f);
    EXPECT_FLOAT_EQ(tilingData.beta1, 0.9f);
    EXPECT_FLOAT_EQ(tilingData.beta2, 0.999f);
    EXPECT_FLOAT_EQ(tilingData.eps, 1e-8f);
    EXPECT_FLOAT_EQ(tilingData.weight_decay, 0.01f);
    EXPECT_FLOAT_EQ(tilingData.beta1_power, 0.9f);
    EXPECT_FLOAT_EQ(tilingData.beta2_power, 0.999f);
}

// 测试：BUFFER_NUM 常量
TEST_F(TestApplyAdamWV2Kernel, TestBufferNum) {
    // Double Buffer 模式，BUFFER_NUM 应该为 2
    EXPECT_EQ(BUFFER_NUM, 2);
}

// 测试：Kernel 类模板实例化
TEST_F(TestApplyAdamWV2Kernel, TestKernelTemplateInstantiation) {
    // 测试 FP32 模板实例化
    KernelApplyAdamWV2<float> kernelFloat;
    EXPECT_NO_THROW(kernelFloat.Init(nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr,
                                  nullptr, nullptr, nullptr));

    // 测试 FP16 模板实例化
    KernelApplyAdamWV2<half> kernelHalf;
    EXPECT_NO_THROW(kernelHalf.Init(nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr, nullptr, nullptr,
                                 nullptr, nullptr, nullptr));

    // 测试 BF16 模板实例化
    KernelApplyAdamWV2<bfloat16_t> kernelBf16;
    EXPECT_NO_THROW(kernelBf16.Init(nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, nullptr, nullptr,
                                   nullptr, nullptr, nullptr));
}
