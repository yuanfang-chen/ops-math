/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_my_apply_adam_w_infershape.cpp
 * \brief MyApplyAdamW infer shape unit tests
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class MyApplyAdamWInferShape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyApplyAdamWInferShape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyApplyAdamWInferShape TearDown" << std::endl;
    }
};

// L0-001: 基础更新 fp32
TEST_F(MyApplyAdamWInferShape, infer_shape_fp32_basic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // var
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // m
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // v
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // grad
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // var out
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // m out
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // v out
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024}, {1024}, {1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// L0-002: 基础更新 fp16
TEST_F(MyApplyAdamWInferShape, infer_shape_fp16_basic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // var
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // m
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // v
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // grad
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024}, {1024}, {1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// L0-003: 基础更新 bf16
TEST_F(MyApplyAdamWInferShape, infer_shape_bf16_basic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},  // var
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},  // m
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},  // v
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},  // grad
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024}, {1024}, {1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// L0-004: 多维 shape
TEST_F(MyApplyAdamWInferShape, infer_shape_multi_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyApplyAdamW",
        {
            {{{32, 32}, {32, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32}, {32, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32}, {32, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32}, {32, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{32, 32}, {32, 32}, {32, 32}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// L0-005: 3D shape
TEST_F(MyApplyAdamWInferShape, infer_shape_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyApplyAdamW",
        {
            {{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 16, 16}, {16, 16, 16}, {16, 16, 16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 动态 shape
TEST_F(MyApplyAdamWInferShape, infer_shape_dynamic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyApplyAdamW",
        {
            {{{-1, -1}, {-1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, -1}, {-1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, -1}, {-1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, -1}, {-1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}, {-1, -1}, {-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}