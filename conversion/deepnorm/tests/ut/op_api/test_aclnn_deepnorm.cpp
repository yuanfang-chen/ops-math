/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>

#include "opdev/make_op_executor.h"
#include "aclnn_deepnorm.h"

const int64_t DATA_SIZE = 1024 * 1024;

class DeepnormTest: public ::testing::Test {
 public:
  DeepnormTest() : l0Executor(nullptr) {}

  aclTensor *CreateContiguousAclTensor(std::vector<int64_t> viewShape, aclDataType dtype) {
    std::vector<int64_t> stride(viewShape.size(), 1);
    for (int i = viewShape.size() - 2; i >= 0; i--) {
      stride[i] = stride[i + 1] * viewShape[i];
    }
    return aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stride.data(), 0,
                           ACL_FORMAT_ND, viewShape.data(), viewShape.size(), data);
  }

  void Clear() {
    l0Executor->kernelLaunchObjList_.clear();
  }

  void SetUp() override {
    auto l2Executor = &l0Executor;
    auto uniqueExecutor = CREATE_EXECUTOR();
    uniqueExecutor.ReleaseTo(l2Executor);
  }

  void TearDown() override {
    delete l0Executor;
  }

 public:
  aclOpExecutor* l0Executor;
  int64_t data[DATA_SIZE] = {0};
};

TEST_F(DeepnormTest, Deepnorm_Float16_3D)
{
  auto x = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT16);
  auto gx = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT16);
  auto gamma = CreateContiguousAclTensor({4}, ACL_FLOAT16);
  auto beta = CreateContiguousAclTensor({4}, ACL_FLOAT16);

  float alpha = 0.3f;
  float epsilon = 1e-6f;

  auto y = l0op::DeepnormD(x, gx, gamma, beta, alpha, epsilon, l0Executor);
  ASSERT_NE(y, nullptr);

  op::ShapeVector expectShapeY({2, 3, 4});
  EXPECT_EQ(op::ToShapeVector(y->GetViewShape()), expectShapeY);
  EXPECT_EQ(y->GetDataType(), op::DataType::DT_FLOAT16);
}

TEST_F(DeepnormTest, Deepnorm_Float32_4D)
{
  auto x = CreateContiguousAclTensor({2, 3, 4, 5}, ACL_FLOAT);
  auto gx = CreateContiguousAclTensor({2, 3, 4, 5}, ACL_FLOAT);
  auto gamma = CreateContiguousAclTensor({4, 5}, ACL_FLOAT);
  auto beta = CreateContiguousAclTensor({4, 5}, ACL_FLOAT);

  float alpha = 0.3f;
  float epsilon = 1e-6f;

  auto y = l0op::DeepnormD(x, gx, gamma, beta, alpha, epsilon, l0Executor);
  ASSERT_NE(y, nullptr);

  op::ShapeVector expectShapeY({2, 3, 4, 5});
  EXPECT_EQ(op::ToShapeVector(y->GetViewShape()), expectShapeY);
  EXPECT_EQ(y->GetDataType(), op::DataType::DT_FLOAT);
}

TEST_F(DeepnormTest, Deepnorm_BFloat16_2D)
{
  auto x = CreateContiguousAclTensor({2, 3}, ACL_BF16);
  auto gx = CreateContiguousAclTensor({2, 3}, ACL_BF16);
  auto gamma = CreateContiguousAclTensor({2, 3}, ACL_BF16);
  auto beta = CreateContiguousAclTensor({2, 3}, ACL_BF16);

  float alpha = 0.3f;
  float epsilon = 1e-6f;

  auto y = l0op::DeepnormD(x, gx, gamma, beta, alpha, epsilon, l0Executor);
  ASSERT_NE(y, nullptr);

  op::ShapeVector expectShapeY({2, 3});
  EXPECT_EQ(op::ToShapeVector(y->GetViewShape()), expectShapeY);
  EXPECT_EQ(y->GetDataType(), op::DataType::DT_BF16);
}

TEST_F(DeepnormTest, Deepnorm_Alpha_0)
{
  auto x = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT16);
  auto gx = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT16);
  auto gamma = CreateContiguousAclTensor({4}, ACL_FLOAT16);
  auto beta = CreateContiguousAclTensor({4}, ACL_FLOAT16);

  float alpha = 0.0f;
  float epsilon = 1e-6f;

  auto y = l0op::DeepnormD(x, gx, gamma, beta, alpha, epsilon, l0Executor);
  ASSERT_NE(y, nullptr);
}

TEST_F(DeepnormTest, Deepnorm_Alpha_1)
{
  auto x = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT16);
  auto gx = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT16);
  auto gamma = CreateContiguousAclTensor({4}, ACL_FLOAT16);
  auto beta = CreateContiguousAclTensor({4}, ACL_FLOAT16);

  float alpha = 1.0f;
  float epsilon = 1e-6f;

  auto y = l0op::DeepnormD(x, gx, gamma, beta, alpha, epsilon, l0Executor);
  ASSERT_NE(y, nullptr);
}
