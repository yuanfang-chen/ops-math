/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
#include <gtest/gtest.h>
#include <iostream>
#include "op_proto_test_util.h"
#include "clip_by_value_v2_proto.h"
#include "common/utils/ut_op_common.h"
#include "util/util.h"

using namespace ge;

class ClipByValueV2Test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "ClipByValueV2Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ClipByValueV2Test TearDown" << std::endl;
  }
};

TEST_F(ClipByValueV2Test, clip_by_value_infershape_scalar_test_success) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_min", create_desc({}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({}, ge::DT_FLOAT));

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDescByName("y");
  std::vector<int64_t> expected_output_shape = {3, 1, 5};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClipByValueV2Test, clip_by_value_infershape_test_sucsess) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_min", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({3, 1, 5}, ge::DT_FLOAT));

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDescByName("y");
  std::vector<int64_t> expected_output_shape = {3, 1, 5};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClipByValueV2Test, clip_by_value_dynamic_infershape_sucsess) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, -1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_min", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({3, 1, 5}, ge::DT_FLOAT));

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDescByName("y");
  std::vector<int64_t> expected_output_shape = {3, -1, 5};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
  EXPECT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
}

TEST_F(ClipByValueV2Test, clip_by_value_empty_tensor_test_sucsess) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, 0, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_min", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({3, 1, 5}, ge::DT_FLOAT));

  auto ret = op.InferShapeAndType();
  EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
  auto output_desc = op.GetOutputDescByName("y");
  std::vector<int64_t> expected_output_shape = {3, 0, 5};
  EXPECT_EQ(output_desc.GetShape().GetDims(), expected_output_shape);
}

TEST_F(ClipByValueV2Test, clip_by_value_verify_test_success) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_min", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({3, 1, 5}, ge::DT_FLOAT));

  EXPECT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
}

TEST_F(ClipByValueV2Test, clip_by_value_verify_scalar_test_success) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_min", create_desc({}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({}, ge::DT_FLOAT));

  EXPECT_EQ(op.VerifyAllAttr(true), ge::GRAPH_SUCCESS);
}

TEST_F(ClipByValueV2Test, clip_by_value_verify_dtype_test_failed) {
  ge::op::ClipByValueV2 op;
  op.UpdateInputDesc("x", create_desc({3, 1, 5}, ge::DT_FLOAT16));
  op.UpdateInputDesc("clip_value_min", create_desc({3, 1, 5}, ge::DT_FLOAT));
  op.UpdateInputDesc("clip_value_max", create_desc({3, 1, 5}, ge::DT_FLOAT));

  EXPECT_EQ(op.VerifyAllAttr(true), ge::GRAPH_FAILED);
}
