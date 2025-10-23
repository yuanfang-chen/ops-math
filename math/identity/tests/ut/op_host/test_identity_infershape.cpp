/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "identity/op_graph/identity_proto.h"
#include "op_proto_test_util.h"
#include "graph/debug/ge_attr_define.h"
#include "utils/attr_utils.h"
#include "graph/utils/graph_utils.h"
#include "graph/utils/node_utils.h"
#include "graph/utils/tensor_utils.h"

class Identity : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "Identity SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "Identity TearDown" << std::endl;
  }
};

TEST_F(Identity, merge_infer_shape_known) {
  const std::vector<std::pair<int64_t, int64_t>> shape_range = {};
  const auto tensor_desc = create_desc_shape_range({32},
                                                   ge::DT_FLOAT16, ge::FORMAT_ND,
                                                   {64},
                                                   ge::FORMAT_ND, shape_range);

  auto op = ge::op::Identity("identity");
  op.UpdateInputDesc("x", tensor_desc);
  EXPECT_EQ(op.InferShapeAndType(), ge::GRAPH_SUCCESS);

  ge::TensorDesc td_y = op.GetOutputDescByName("y");
  std::vector<int64_t> expected_output_shape_y = {32};
  std::vector<std::pair<int64_t, int64_t>> output_shape_range_y;
  std::vector<std::pair<int64_t, int64_t>> expected_shape_range_y = {};
  EXPECT_EQ(td_y.GetDataType(), ge::DT_FLOAT16);
  EXPECT_EQ(td_y.GetShape().GetDims(), expected_output_shape_y);
  EXPECT_EQ(td_y.GetShapeRange(output_shape_range_y), ge::GRAPH_SUCCESS);
  EXPECT_EQ(output_shape_range_y, expected_shape_range_y);
}