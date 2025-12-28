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
 * \file test_aclnn_tanh_grad.cpp
 * \brief TanhGrad ACLNN接口测试
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"
#include <cmath>

#include "opdev/platform.h"
#include "../../../op_api/aclnn_tanh_grad.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class AclnnTanhGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "aclnn_tanh_grad_test SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "aclnn_tanh_grad_test TearDown" << endl;
    }
};

// TanhGrad计算公式: dx = dy * (1 - y^2)
vector<float> CalculateTanhGrad(const vector<float>& y, const vector<float>& dy)
{
    vector<float> result;
    result.reserve(y.size());
    for (size_t i = 0; i < y.size(); ++i) {
        result.push_back(dy[i] * (1.0f - y[i] * y[i]));
    }
    return result;
}

TEST_F(AclnnTanhGradTest, case_01_float32_2d)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    // 准备输入数据: y (tanh的输出，范围在(-1, 1))
    vector<float> y_data = {0.5f, -0.3f, 0.8f, -0.9f, 0.1f, -0.7f, 0.4f, 0.6f};
    // 准备输入数据: dy (梯度)
    vector<float> dy_data = {1.0f, 2.0f, -1.0f, 0.5f, 1.5f, -2.0f, 0.8f, 1.2f};
    
    // 计算期望输出
    vector<float> expected_dx = CalculateTanhGrad(y_data, dy_data);
    
    // 创建Tensor描述符
    auto yDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(y_data);
    auto dyDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(dy_data);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    // 创建OP_API_UT实例
    auto ut = OP_API_UT(aclnnTanhGrad, INPUT(yDesc, dyDesc), OUTPUT(outDesc));

    // 测试获取workspace大小
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_GT(workspace_size, 0) << "Workspace size should be greater than 0";
    
    cout << "Workspace size: " << workspace_size << " bytes" << endl;
    
    // 测试执行算子
    aclRet = ut.TestExecute();
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    // 验证输出结果
    auto output_tensor = ut.GetOutputTensor(0);
    ASSERT_TRUE(output_tensor != nullptr);
    
    vector<float> actual_dx = output_tensor->GetDataVector<float>();
    EXPECT_EQ(actual_dx.size(), expected_dx.size());
    
    // 比较结果
    const float rtol = 1e-5f;
    const float atol = 1e-6f;
    for (size_t i = 0; i < actual_dx.size(); ++i) {
        float diff = std::abs(actual_dx[i] - expected_dx[i]);
        float max_val = std::max(std::abs(actual_dx[i]), std::abs(expected_dx[i]));
        
        EXPECT_TRUE(diff <= atol + rtol * max_val)
            << "Mismatch at index " << i << ": actual=" << actual_dx[i] 
            << ", expected=" << expected_dx[i] << ", diff=" << diff;
    }
}

TEST_F(AclnnTanhGradTest, case_02_float16_3d)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    // 准备float16数据
    vector<half> y_data = {
        half(0.5f), half(-0.3f), half(0.8f), half(-0.9f),
        half(0.1f), half(-0.7f), half(0.4f), half(0.6f),
        half(0.2f), half(-0.4f), half(0.9f), half(-0.1f)
    };
    
    vector<half> dy_data = {
        half(1.0f), half(2.0f), half(-1.0f), half(0.5f),
        half(1.5f), half(-2.0f), half(0.8f), half(1.2f),
        half(-0.5f), half(1.0f), half(2.0f), half(-1.5f)
    };
    
    // 计算期望输出
    vector<half> expected_dx;
    for (size_t i = 0; i < y_data.size(); ++i) {
        float y_f = static_cast<float>(y_data[i]);
        float dy_f = static_cast<float>(dy_data[i]);
        float dx_f = dy_f * (1.0f - y_f * y_f);
        expected_dx.push_back(half(dx_f));
    }
    
    // 创建Tensor描述符
    auto yDesc = TensorDesc({2, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Value(y_data);
    auto dyDesc = TensorDesc({2, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Value(dy_data);
    auto outDesc = TensorDesc({2, 2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTanhGrad, INPUT(yDesc, dyDesc), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    aclRet = ut.TestExecute();
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    auto output_tensor = ut.GetOutputTensor(0);
    ASSERT_TRUE(output_tensor != nullptr);
    
    vector<half> actual_dx = output_tensor->GetDataVector<half>();
    EXPECT_EQ(actual_dx.size(), expected_dx.size());
    
    // float16精度要求较低
    const float rtol = 1e-2f;
    const float atol = 1e-3f;
    for (size_t i = 0; i < actual_dx.size(); ++i) {
        float actual_f = static_cast<float>(actual_dx[i]);
        float expected_f = static_cast<float>(expected_dx[i]);
        float diff = std::abs(actual_f - expected_f);
        float max_val = std::max(std::abs(actual_f), std::abs(expected_f));
        
        EXPECT_TRUE(diff <= atol + rtol * max_val)
            << "Mismatch at index " << i << ": actual=" << actual_f 
            << ", expected=" << expected_f << ", diff=" << diff;
    }
}

TEST_F(AclnnTanhGradTest, case_03_broadcast_shape)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    // 测试广播场景: y形状(3, 1), dy形状(3, 4)，输出应为(3, 4)
    vector<float> y_data = {0.5f, -0.3f, 0.8f};  // 形状(3, 1)
    vector<float> dy_data = {
        1.0f, 2.0f, -1.0f, 0.5f,
        1.5f, -2.0f, 0.8f, 1.2f,
        -0.5f, 1.0f, 2.0f, -1.5f
    };  // 形状(3, 4)
    
    // 计算期望输出
    vector<float> expected_dx;
    for (int i = 0; i < 3; ++i) {
        float y = y_data[i];
        float y_sq = y * y;
        for (int j = 0; j < 4; ++j) {
            float dy = dy_data[i * 4 + j];
            expected_dx.push_back(dy * (1.0f - y_sq));
        }
    }
    
    auto yDesc = TensorDesc({3, 1}, ACL_FLOAT, ACL_FORMAT_ND).Value(y_data);
    auto dyDesc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(dy_data);
    auto outDesc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTanhGrad, INPUT(yDesc, dyDesc), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    aclRet = ut.TestExecute();
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    auto output_tensor = ut.GetOutputTensor(0);
    ASSERT_TRUE(output_tensor != nullptr);
    
    vector<float> actual_dx = output_tensor->GetDataVector<float>();
    EXPECT_EQ(actual_dx.size(), expected_dx.size());
    
    const float rtol = 1e-5f;
    const float atol = 1e-6f;
    for (size_t i = 0; i < actual_dx.size(); ++i) {
        float diff = std::abs(actual_dx[i] - expected_dx[i]);
        float max_val = std::max(std::abs(actual_dx[i]), std::abs(expected_dx[i]));
        
        EXPECT_TRUE(diff <= atol + rtol * max_val)
            << "Mismatch at index " << i << ": actual=" << actual_dx[i] 
            << ", expected=" << expected_dx[i] << ", diff=" << diff;
    }
}

TEST_F(AclnnTanhGradTest, case_04_large_tensor_performance)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    // 测试大张量性能
    const int64_t batch_size = 16;
    const int64_t height = 128;
    const int64_t width = 128;
    const int64_t total_elements = batch_size * height * width;
    
    // 生成随机数据
    vector<float> y_data(total_elements);
    vector<float> dy_data(total_elements);
    
    srand(12345);
    for (int64_t i = 0; i < total_elements; ++i) {
        y_data[i] = static_cast<float>(rand()) / RAND_MAX * 1.8f - 0.9f;  // 范围(-0.9, 0.9)
        dy_data[i] = static_cast<float>(rand()) / RAND_MAX * 4.0f - 2.0f; // 范围(-2.0, 2.0)
    }
    
    auto yDesc = TensorDesc({batch_size, height, width}, ACL_FLOAT, ACL_FORMAT_ND).Value(y_data);
    auto dyDesc = TensorDesc({batch_size, height, width}, ACL_FLOAT, ACL_FORMAT_ND).Value(dy_data);
    auto outDesc = TensorDesc({batch_size, height, width}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTanhGrad, INPUT(yDesc, dyDesc), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    cout << "Large tensor workspace size: " << workspace_size << " bytes" << endl;
    cout << "Tensor size: " << total_elements << " elements, " 
         << total_elements * sizeof(float) << " bytes" << endl;
    
    // 测试执行时间
    auto start_time = chrono::high_resolution_clock::now();
    aclRet = ut.TestExecute();
    auto end_time = chrono::high_resolution_clock::now();
    
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    auto duration = chrono::duration_cast<chrono::milliseconds>(end_time - start_time);
    cout << "Execution time for " << total_elements << " elements: " 
         << duration.count() << " ms" << endl;
}

TEST_F(AclnnTanhGradTest, case_05_edge_cases)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);

    // 测试边界情况
    vector<float> y_data = {
        0.0f,      // y=0, dx=dy
        0.999f,    // y接近1
        -0.999f,   // y接近-1
        0.5f,      // 正常值
        -0.5f      // 正常负值
    };
    
    vector<float> dy_data = {
        1.0f,
        1.0f,
        1.0f,
        2.0f,
        3.0f
    };
    
    // 计算期望值
    vector<float> expected_dx = {
        1.0f,                    // 1 * (1 - 0) = 1
        1.0f * (1 - 0.999f*0.999f), // 接近0
        1.0f * (1 - 0.999f*0.999f), // 接近0
        2.0f * (1 - 0.25f),     // 2 * 0.75 = 1.5
        3.0f * (1 - 0.25f)      // 3 * 0.75 = 2.25
    };
    
    auto yDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Value(y_data);
    auto dyDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Value(dy_data);
    auto outDesc = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnTanhGrad, INPUT(yDesc, dyDesc), OUTPUT(outDesc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    aclRet = ut.TestExecute();
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    
    auto output_tensor = ut.GetOutputTensor(0);
    ASSERT_TRUE(output_tensor != nullptr);
    
    vector<float> actual_dx = output_tensor->GetDataVector<float>();
    EXPECT_EQ(actual_dx.size(), expected_dx.size());
    
    const float rtol = 1e-5f;
    const float atol = 1e-6f;
    for (size_t i = 0; i < actual_dx.size(); ++i) {
        float diff = std::abs(actual_dx[i] - expected_dx[i]);
        float max_val = std::max(std::abs(actual_dx[i]), std::abs(expected_dx[i]));
        
        EXPECT_TRUE(diff <= atol + rtol * max_val)
            << "Mismatch at index " << i << ": actual=" << actual_dx[i] 
            << ", expected=" << expected_dx[i] << ", diff=" << diff;
        
        if (i == 0) {
            EXPECT_NEAR(actual_dx[i], dy_data[i], 1e-6f) << "When y=0, dx should equal dy";
        }
    }
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}