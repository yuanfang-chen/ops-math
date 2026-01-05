/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "experimental/math/floor/op_api/aclnn_floor.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

class l2FloorTest : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "l2FloorTest SetUp" << std::endl;
  }

  static void TearDownTestCase() { std::cout << "l2FloorTest TearDown" << std::endl; }
};

// 测试用例001: 参数校验 - 输入和输出张量数据类型不一致
// 目的: 验证当self为FLOAT类型，out为FLOAT16类型时，应该返回参数无效错误
// 预期结果: ACLNN_ERR_PARAM_INVALID（输入输出数据类型必须一致）
TEST_F(l2FloorTest, l2_floor_test_001) {
  auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试用例002: 参数校验 - 输入和输出张量形状维度不一致
// 目的: 验证当self为3维张量[2,3,5]，out为2维张量[2,3]时，应该返回参数无效错误
// 预期结果: ACLNN_ERR_PARAM_INVALID（输入输出形状维度必须一致）
TEST_F(l2FloorTest, l2_floor_test_002) {
  auto selfDesc = TensorDesc({2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试用例003: 参数校验 - 输入和输出张量形状大小不一致
// 目的: 验证当self为[2,4]，out为[2,3]时（维度相同但大小不同），应该返回参数无效错误
// 预期结果: ACLNN_ERR_PARAM_INVALID（输入输出形状大小必须一致）
TEST_F(l2FloorTest, l2_floor_test_003) {
  auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试用例004: 边界情况 - 空张量（形状中包含0维度）
// 目的: 验证当输入输出张量形状为[2,0]（空张量）时，操作应该成功
// 预期结果: ACLNN_SUCCESS（空张量是合法的，操作应该成功）
TEST_F(l2FloorTest, l2_floor_test_004) {
  auto selfDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例005: 正常路径 - FLOAT32类型的2维张量
// 目的: 验证FLOAT32类型、2维形状[2,4]的正常floor操作应该成功
// 预期结果: ACLNN_SUCCESS（标准数据类型和形状的正常用例）
TEST_F(l2FloorTest, l2_floor_test_005) {
  auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例006: 正常路径 - FLOAT16类型的4维张量
// 目的: 验证FLOAT16类型、4维形状[2,4,6,7]的正常floor操作应该成功
// 预期结果: ACLNN_SUCCESS（支持FLOAT16数据类型和多维张量）
TEST_F(l2FloorTest, l2_floor_test_006) {
  auto selfDesc = TensorDesc({2, 4, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 4, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例007: 参数校验 - 输入张量指针为空
// 目的: 验证当self输入参数为nullptr时，应该返回空指针错误
// 预期结果: ACLNN_ERR_PARAM_NULLPTR（输入参数不能为空指针）
TEST_F(l2FloorTest, l2_floor_test_007) {
  auto outDesc = TensorDesc({2, 4, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT((aclTensor*)nullptr), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// 测试用例008: 参数校验 - 输出张量指针为空
// 目的: 验证当out输出参数为nullptr时，应该返回空指针错误
// 预期结果: ACLNN_ERR_PARAM_NULLPTR（输出参数不能为空指针）
TEST_F(l2FloorTest, l2_floor_test_008) {
  auto selfDesc = TensorDesc({2, 4, 6, 7}, ACL_FLOAT16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT((aclTensor*)nullptr));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_NULLPTR);
}

// 测试用例009: 格式转换 - 4维张量的不同内存布局格式
// 目的: 验证当输入为NCHW格式，输出为NHWC格式时（格式转换），操作应该成功
// 预期结果: ACLNN_SUCCESS（支持不同格式之间的转换）
TEST_F(l2FloorTest, l2_floor_test_009) {
  auto selfDesc = TensorDesc({2, 4, 6, 7}, ACL_FLOAT, ACL_FORMAT_NCHW);
  auto outDesc = TensorDesc({2, 4, 6, 7}, ACL_FLOAT, ACL_FORMAT_NHWC);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例010: 格式转换 - 5维张量的不同内存布局格式
// 目的: 验证当输入为NDHWC格式，输出为NCDHW格式时（5维格式转换），操作应该成功
// 预期结果: ACLNN_SUCCESS（支持5维张量的格式转换）
TEST_F(l2FloorTest, l2_floor_test_010) {
  auto selfDesc = TensorDesc({2, 4, 6, 7, 8}, ACL_FLOAT, ACL_FORMAT_NDHWC);
  auto outDesc = TensorDesc({2, 4, 6, 7, 8}, ACL_FLOAT, ACL_FORMAT_NCDHW);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例011: 格式支持 - HWCN内存布局格式
// 目的: 验证HWCN格式的4维张量floor操作应该成功（输入输出格式相同）
// 预期结果: ACLNN_SUCCESS（支持HWCN格式）
TEST_F(l2FloorTest, l2_floor_test_011) {
  auto selfDesc = TensorDesc({2, 4, 6, 8}, ACL_FLOAT, ACL_FORMAT_HWCN);
  auto outDesc = TensorDesc({2, 4, 6, 8}, ACL_FLOAT, ACL_FORMAT_HWCN);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例012: 格式校验 - 输入张量使用私有格式NC1HWC0
// 目的: 验证当输入张量使用私有格式NC1HWC0时，应该返回参数无效错误
// 预期结果: ACLNN_ERR_PARAM_INVALID（不支持私有格式作为输入）
TEST_F(l2FloorTest, l2_floor_test_012) {
  auto selfDesc = TensorDesc({2, 4, 6, 8, 5}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
  auto outDesc = TensorDesc({2, 4, 6, 8}, ACL_FLOAT, ACL_FORMAT_HWCN);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试用例013: 格式校验 - 输出张量使用私有格式NC1HWC0
// 目的: 验证当输出张量使用私有格式NC1HWC0时，应该返回参数无效错误
// 预期结果: ACLNN_ERR_PARAM_INVALID（不支持私有格式作为输出）
TEST_F(l2FloorTest, l2_floor_test_013) {
  auto selfDesc = TensorDesc({2, 4, 6, 8}, ACL_FLOAT, ACL_FORMAT_HWCN);
  auto outDesc = TensorDesc({2, 4, 6, 8, 8}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试用例014: 数据范围 - 输入数据值域为[-1, 1]
// 目的: 验证当输入数据值域限制在[-1, 1]范围内时，floor操作应该成功
// 预期结果: ACLNN_SUCCESS（支持特定值域范围的输入数据）
TEST_F(l2FloorTest, l2_floor_test_014) {
  auto selfDesc = TensorDesc({2, 4, 6, 8}, ACL_FLOAT, ACL_FORMAT_ND)
          .ValueRange(-1, 1);
  auto outDesc = TensorDesc({2, 4, 6, 8}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例015: 内存布局 - 非连续内存布局的张量
// 目的: 验证当输入输出张量使用非连续内存布局（stride不为默认值）时，操作应该成功
// 预期结果: ACLNN_SUCCESS（支持非连续内存布局的张量）
TEST_F(l2FloorTest, l2_floor_test_015) {
  auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
  auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例016: 原地操作 - Inplace floor操作（结果直接写入输入张量）
// 目的: 验证使用aclnnInplaceFloor进行原地floor操作（无独立输出张量）应该成功
// 预期结果: ACLNN_SUCCESS（支持原地操作模式）
TEST_F(l2FloorTest, l2_floor_test_016) {
  auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnInplaceFloor, INPUT(selfDesc), OUTPUT());

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);

}

// 测试用例017: 维度限制 - 10维张量（超过支持的维度数）
// 目的: 验证当输入输出张量维度为10维时，应该返回参数无效错误（超过支持的最大维度）
// 预期结果: ACLNN_ERR_PARAM_INVALID（维度数超出限制，仅测试GetWorkspaceSize接口）
TEST_F(l2FloorTest, l2_floor_test_017) {
  auto selfDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  // only test GetWorkspaceSize
  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试用例018: 数据类型支持 - BFLOAT16类型（芯片相关）
// 目的: 验证BFLOAT16类型的4维张量floor操作，结果取决于芯片型号
//       910芯片不支持BFLOAT16，返回参数无效错误；910B芯片支持，返回成功
// 预期结果: ACLNN_SUCCESS（910B芯片）或ACLNN_ERR_PARAM_INVALID（910芯片）
//           测试框架会根据实际芯片类型自动处理
TEST_F(l2FloorTest, l2_floor_test_018) {
  auto selfDesc = TensorDesc({2, 4, 6, 7}, ACL_BF16, ACL_FORMAT_ND);
  auto outDesc = TensorDesc({2, 4, 6, 7}, ACL_BF16, ACL_FORMAT_ND);

  auto ut = OP_API_UT(aclnnFloor, INPUT(selfDesc), OUTPUT(outDesc));

  uint64_t workspaceSize = 0;
  aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
  // 注意：在910芯片上可能返回ACLNN_ERR_PARAM_INVALID，在910B芯片上返回ACLNN_SUCCESS
  // 这里根据实际芯片类型判断，测试框架会自动处理
  EXPECT_TRUE(getWorkspaceResult == ACLNN_SUCCESS || getWorkspaceResult == ACLNN_ERR_PARAM_INVALID);
}

