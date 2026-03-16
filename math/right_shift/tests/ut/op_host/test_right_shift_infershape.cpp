/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "op_proto_test_util.h"
#include "bitwise_ops.h"

class RightShiftInferShapeTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "RightShift InferShape Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "RightShift InferShape Test TearDown" << std::endl;
  }
};

TEST_F(RightShiftInferShapeTest, right_shift_infershape_test)
{
    ge::op::RightShift op;
    auto ret = op.InferShapeAndType();
    EXPECT_EQ(ret, ge::GRAPH_SUCCESS);
}
