/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h> // NOLINT
#include <iostream>
#include "infershape_test_util.h"
#include "ut_op_common.h"
#include "../../../../op_host/reduce_nansum_def.cpp"
#include "log/log.h"

class ReduceNansum : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ReduceNansum SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ReduceNansum TearDown" << std::endl;
    }
};

TEST_F(ReduceNansum, test_reduce_nansum_infershape_axes_0_keepdims_1)
{
    ge::op::ReduceNansum op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT));
    op.SetAttr("axes", 0);
    op.SetAttr("keepdims", 1);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_shape = op.GetOutputDesc("y").GetShape();
    EXPECT_EQ(output_shape.GetDim(0), 1);
    EXPECT_EQ(output_shape.GetDim(1), 128);
}

TEST_F(ReduceNansum, test_reduce_nansum_infershape_axes_1_keepdims_1)
{
    ge::op::ReduceNansum op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT));
    op.SetAttr("axes", 1);
    op.SetAttr("keepdims", 1);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_shape = op.GetOutputDesc("y").GetShape();
    EXPECT_EQ(output_shape.GetDim(0), 4);
    EXPECT_EQ(output_shape.GetDim(1), 1);
}

TEST_F(ReduceNansum, test_reduce_nansum_infershape_axes_all_keepdims_1)
{
    ge::op::ReduceNansum op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT));
    op.SetAttr("axes", -1);
    op.SetAttr("keepdims", 1);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_shape = op.GetOutputDesc("y").GetShape();
    EXPECT_EQ(output_shape.GetDim(0), 1);
    EXPECT_EQ(output_shape.GetDim(1), 1);
}

TEST_F(ReduceNansum, test_reduce_nansum_infershape_axes_0_keepdims_0)
{
    ge::op::ReduceNansum op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT));
    op.SetAttr("axes", 0);
    op.SetAttr("keepdims", 0);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_shape = op.GetOutputDesc("y").GetShape();
    EXPECT_EQ(output_shape.GetDimNum(), 1);
    EXPECT_EQ(output_shape.GetDim(0), 128);
}

TEST_F(ReduceNansum, test_reduce_nansum_infershape_dtype_consistency)
{
    ge::op::ReduceNansum op;
    op.UpdateInputDesc("x", create_desc({4, 128}, ge::DT_FLOAT16));
    op.SetAttr("axes", 0);
    op.SetAttr("keepdims", 1);

    EXPECT_EQ(InferShapeTest(op), ge::GRAPH_SUCCESS);
    EXPECT_EQ(InferDataTypeTest(op), ge::GRAPH_SUCCESS);

    auto output_dtype = op.GetOutputDesc("y").GetDataType();
    EXPECT_EQ(output_dtype, ge::DT_FLOAT16);
}
