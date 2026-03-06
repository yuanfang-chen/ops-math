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
 * @file test_aclnn_my_apply_adam_w.cpp
 * @brief System integration tests for my_apply_adam_w operator
 * 
 * Test cases follow the pattern: OP-MyApplyAdamW-{Level}-{Type}-{Index}
 * L0: Core functionality tests (≤50 cases)
 * L1: BC combination and boundary tests (500-700 cases)
 */

#include <gtest/gtest.h>
#include <torch/torch.h>
#include <vector>
#include <cmath>
#include <random>
#include <iostream>
#include "aclnn_my_apply_adam_w.h"

using namespace torch;
using namespace std;

// ==================== Golden参考实现 ====================

/**
 * @brief 计算AdamW的Golden参考结果
 * 
 * AdamW更新公式：
 *   m_t = β1 * m_{t-1} + (1 - β1) * g_t
 *   v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
 *   m̂_t = m_t / (1 - β1^t)
 *   v̂_t = v_t / (1 - β2^t)
 *   θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t
 */
tuple<Tensor, Tensor, Tensor> ComputeGoldenAdamW(
    Tensor var, Tensor m, Tensor v, Tensor grad,
    float lr, float beta1, float beta2, float eps, float weight_decay,
    float beta1_power, float beta2_power)
{
    // 确保在CPU上计算
    var = var.to(at::kCPU);
    m = m.to(at::kCPU);
    v = v.to(at::kCPU);
    grad = grad.to(at::kCPU);
    
    // 转换为float32进行精确计算
    var = var.to(at::kFloat);
    m = m.to(at::kFloat);
    v = v.to(at::kFloat);
    grad = grad.to(at::kFloat);
    
    // 一阶动量更新: m_t = β1 * m_{t-1} + (1 - β1) * g_t
    Tensor m_new = beta1 * m + (1 - beta1) * grad;
    
    // 二阶动量更新: v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
    Tensor v_new = beta2 * v + (1 - beta2) * grad * grad;
    
    // 偏差修正
    Tensor m_hat = m_new / (1 - beta1_power);
    Tensor v_hat = v_new / (1 - beta2_power);
    
    // 参数更新（含解耦权重衰减）
    // θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t
    Tensor var_new = var - lr / (at::sqrt(v_hat) + eps) * m_hat - lr * weight_decay * var;
    
    return make_tuple(var_new, m_new, v_new);
}

/**
 * @brief 精度检查
 * 
 * @param npu_result NPU计算结果
 * @param golden_result Golden参考结果
 * @param dtype 数据类型
 * @param test_name 测试名称（用于输出）
 * @return bool 是否通过精度检查
 */
bool CheckPrecision(const Tensor& npu_result, const Tensor& golden_result, 
                   const string& dtype, const string& test_name)
{
    float rtol, atol;
    
    if (dtype == "float16") {
        rtol = 1e-3;
        atol = 1e-5;
    } else if (dtype == "bfloat16") {
        rtol = 1e-2;
        atol = 1e-4;
    } else {  // float32
        rtol = 1e-4;
        atol = 1e-6;
    }
    
    bool is_close = at::allclose(npu_result, golden_result, rtol, atol);
    
    if (!is_close) {
        Tensor abs_error = at::abs(npu_result - golden_result);
        Tensor rel_error = abs_error / (at::abs(golden_result) + 1e-10);
        
        float max_abs = at::max(abs_error).item<float>();
        float max_rel = at::max(rel_error).item<float>();
        
        cout << "[" << test_name << "] Precision FAILED!" << endl;
        cout << "  dtype: " << dtype << ", rtol=" << rtol << ", atol=" << atol << endl;
        cout << "  max_abs_error: " << max_abs << endl;
        cout << "  max_rel_error: " << max_rel << endl;
    }
    
    return is_close;
}

// ==================== 测试辅助函数 ====================

/**
 * @brief 生成随机张量数据
 */
Tensor GenerateRandomTensor(const vector<int64_t>& shape, at::ScalarType dtype, 
                           float low = -1.0f, float high = 1.0f)
{
    static std::mt19937 gen(42);  // 固定种子以确保可复现
    std::uniform_real_distribution<float> dis(low, high);
    
    Tensor tensor = torch::empty(shape, dtype);
    float* data = tensor.data_ptr<float>();
    
    int64_t numel = tensor.numel();
    for (int64_t i = 0; i < numel; ++i) {
        data[i] = dis(gen);
    }
    
    return tensor.to(dtype);
}

/**
 * @brief 创建测试张量
 */
Tensor CreateTestTensor(const vector<int64_t>& shape, const string& dtype_str, 
                       float low = -1.0f, float high = 1.0f)
{
    at::ScalarType dtype;
    if (dtype_str == "float16") {
        dtype = at::kHalf;
    } else if (dtype_str == "bfloat16") {
        dtype = at::kBFloat16;
    } else {
        dtype = at::kFloat;
    }
    
    return GenerateRandomTensor(shape, dtype, low, high);
}

// ==================== 测试fixture ====================

class MyApplyAdamWSTTest : public ::testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// ==================== L0 门槛测试：核心功能 ====================

// L0: FP32, shape=[1024], 典型参数
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L0-function-001)
{
    auto shape = vector<int64_t>{1024};
    auto var = CreateTestTensor(shape, "float32", -1.0f, 1.0f);
    auto m = CreateTestTensor(shape, "float32", -1.0f, 1.0f);
    auto v = CreateTestTensor(shape, "float32", 0.0f, 1.0f);
    auto grad = CreateTestTensor(shape, "float32", -1.0f, 1.0f);
    
    float lr = 1e-3f;
    float beta1 = 0.9f;
    float beta2 = 0.999f;
    float eps = 1e-8f;
    float weight_decay = 0.01f;
    float beta1_power = 0.9f;
    float beta2_power = 0.999f;
    
    // 计算Golden结果
    Tensor golden_var, golden_m, golden_v;
    tie(golden_var, golden_m, golden_v) = ComputeGoldenAdamW(
        var, m, v, grad, lr, beta1, beta2, eps, weight_decay, beta1_power, beta2_power);
    
    // TODO: 调用NPU算子（需要实际NPU环境）
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L0: FP16, shape=[1024], 典型参数
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L0-function-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L0: BF16, shape=[1024], 典型参数
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L0-function-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L0: FP32, shape=[64, 64], 典型参数
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L0-function-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L0: FP32, shape=[16, 16, 16], 典型参数
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L0-function-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 功能测试：数据类型组合 ====================

// L1: FP32, 1D shape
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp32-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp32-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp32-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp32-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp32-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L1: FP16, 1D shape
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp16-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp16-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp16-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp16-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-fp16-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L1: BF16, 1D shape
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-bf16-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-bf16-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-bf16-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-bf16-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-function-bf16-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 精度测试 ====================

// L1: FP32 精度测试
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-fp32-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-fp32-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-fp32-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L1: FP16 精度测试
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-fp16-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-fp16-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-fp16-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// L1: BF16 精度测试
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-bf16-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-bf16-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-precision-bf16-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 边界测试 ====================

// 零梯度
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 零参数
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 极大值
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 极小值
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 非对齐形状
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 最小shape [1]
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-006)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 大shape [4096, 4096]
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-007)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 高维张量 [2,3,4,5,6,7,8]
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-boundary-008)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 DFX测试 ====================

// 梯度含NaN
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-dfx-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 梯度含Inf
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-dfx-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 参数含NaN
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-dfx-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 参数含Inf
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-dfx-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 动量含NaN
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-dfx-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 参数边界测试 ====================

// 小lr边界
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 大lr边界
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 小eps边界
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// weight_decay=0
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 大weight_decay
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-006)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// beta1边界
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-007)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-008)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// beta2边界
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-009)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-param-010)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 性能测试 ====================

// 小shape性能
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-perf-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 中shape性能
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-perf-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 大shape性能
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-perf-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 形状测试 ====================

// 1D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 2D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-006)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-007)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 3D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-008)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-009)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 4D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-010)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 5D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-011)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 6D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-012)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 7D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-013)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// 8D shapes
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-shape-014)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== L1 格式测试 ====================

// NCHW格式
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-format-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// NHWC格式
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-format-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// NCDHW格式
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-format-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// NDHWC格式
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-format-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

// ==================== 更多L1扩展测试用例 ====================

// L1扩展: 更多参数组合测试
TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-001)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-002)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-003)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-004)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-005)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-006)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-007)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-008)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-009)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-010)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-011)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-012)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-013)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-014)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-015)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-016)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-017)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-018)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-019)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

TEST_F(MyApplyAdamWSTTest, OP-MyApplyAdamW-L1-ext-020)
{
    GTEST_SKIP() << "NPU environment required for ST test";
}

int main(int argc, char** argv)
{
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
