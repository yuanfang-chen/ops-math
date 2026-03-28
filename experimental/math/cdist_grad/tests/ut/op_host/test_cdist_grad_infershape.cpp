/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
* 我们正常的版权申明，下面是我们的备注
*
* NOTE: Portions of this code were AI-generated and have been
* technically reviewed for functional accuracy and security
*/

/*!
 * \file test_cdist_grad_infershape.cpp
 * \brief CdistGrad InferShape UT - Iteration 1 & 3
 *
 * InferShape rule: grad_x1 shape = x1 shape (input index 1)
 *
 * Iteration 1:
 * - UT-IS-001: 3D input shape propagation
 * - UT-IS-003: dtype propagation (fp32)
 *
 * Iteration 3:
 * - UT-IS-004: fp16 dtype propagation
 */

#include <gtest/gtest.h>
#include "infershape_case_executor.h"

using TensorDesc = gert::InfershapeContextPara::TensorDescription;
using OpAttr = gert::InfershapeContextPara::OpAttr;

// Helper: Create an InfershapeContextPara for CdistGrad
// Inputs:
//   0: grad_output (B, P, R) or (P, R)
//   1: x1 (B, P, M) or (P, M)
//   2: x2 (B, R, M) or (R, M)
//   3: cdist_result (B, P, R) or (P, R)
// Attr: p (float)
// Output: grad_x1 (same shape as x1)
static gert::InfershapeContextPara MakeInfershapePara3D(
    int64_t B, int64_t P, int64_t R, int64_t M,
    float pValue = 2.0f,
    ge::DataType dtype = ge::DT_FLOAT)
{
    gert::StorageShape gradOutputShape({B, P, R}, {B, P, R});
    gert::StorageShape x1Shape({B, P, M}, {B, P, M});
    gert::StorageShape x2Shape({B, R, M}, {B, R, M});
    gert::StorageShape cdistResultShape({B, P, R}, {B, P, R});

    // Output placeholder (will be inferred)
    gert::StorageShape outputPlaceholder({1}, {1});

    std::vector<OpAttr> attrs = {
        OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(pValue)),
    };

    std::vector<TensorDesc> inputs = {
        TensorDesc(gradOutputShape, dtype, ge::FORMAT_ND),
        TensorDesc(x1Shape, dtype, ge::FORMAT_ND),
        TensorDesc(x2Shape, dtype, ge::FORMAT_ND),
        TensorDesc(cdistResultShape, dtype, ge::FORMAT_ND),
    };
    std::vector<TensorDesc> outputs = {
        TensorDesc(outputPlaceholder, dtype, ge::FORMAT_ND),
    };

    return gert::InfershapeContextPara("CdistGrad", inputs, outputs, attrs);
}

// ============================================================================
// Iteration 1: 3D input + fp32 core path
// ============================================================================

// UT-IS-001: 3D input x1=(2,4,5) => grad_x1=(2,4,5)
TEST(CdistGradInferShape, 3D_BasicShape)
{
    auto para = MakeInfershapePara3D(2, 4, 3, 5);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 4, 5}});
}

// UT-IS-003: dtype propagation - x1 fp32 => grad_x1 fp32
// (The InferShape function only copies shape, dtype is handled by framework)
// Here we verify the shape is correct with fp32 input
TEST(CdistGradInferShape, 3D_FP32_DtypePropagation)
{
    auto para = MakeInfershapePara3D(1, 2, 3, 8, 2.0f, ge::DT_FLOAT);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 2, 8}});
}

// Additional: Different B, P, M values
TEST(CdistGradInferShape, 3D_DifferentShape)
{
    auto para = MakeInfershapePara3D(4, 10, 20, 16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{4, 10, 16}});
}

// Additional: Single batch, single row
TEST(CdistGradInferShape, 3D_SingleBatchRow)
{
    auto para = MakeInfershapePara3D(1, 1, 1, 3);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 1, 3}});
}

// Additional: Large dimensions
TEST(CdistGradInferShape, 3D_LargeDimensions)
{
    auto para = MakeInfershapePara3D(8, 100, 200, 64);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{8, 100, 64}});
}

// ============================================================================
// Iteration 3: fp16 dtype support
// ============================================================================

// UT-IS-004: fp16 dtype propagation
// x1=(2,4,5) fp16 => grad_x1=(2,4,5)
// InferShape only copies shape; grad_x1 should be fp16 (same as x1 input dtype)
TEST(CdistGradInferShape, 3D_FP16_DtypePropagation)
{
    auto para = MakeInfershapePara3D(2, 4, 3, 5, 2.0f, ge::DT_FLOAT16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 4, 5}});
}

// Additional: fp16 with different shape
TEST(CdistGradInferShape, 3D_FP16_DifferentShape)
{
    auto para = MakeInfershapePara3D(1, 8, 10, 32, 1.0f, ge::DT_FLOAT16);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{1, 8, 32}});
}
