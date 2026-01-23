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
#include <vector>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class Im2colInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "Im2colInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "Im2colInfershapeTest TearDown" << std::endl;
    }
};

TEST_F(Im2colInfershapeTest, im2col_infer_shape_fp16_calcpad)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Im2col",
        {
            {{{1, 2, 6, 19}, {1, 2, 6, 12}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NCHW},
        },
        {
            {"ksizes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({3, 6})},
            {"strides", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"dilations", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({2, 3})},
            {"padding_mode", Ops::Math::AnyValue::CreateFrom<std::string>("CALCULATED")},
            {"pads", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 1, 2})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 36, 2, 7},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Im2colInfershapeTest, im2col_infer_shape_fp16_samepad)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Im2col",
        {
            {{{29, 53, 37, 1}, {29, 53, 37, 1}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"ksizes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({14, 22})},
            {"strides", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1})},
            {"dilations", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1})},
            {"padding_mode", Ops::Math::AnyValue::CreateFrom<std::string>("SAME")},
            {"pads", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {29, 53, 37, 308},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Im2colInfershapeTest, im2col_infer_shape_fp16_validpad)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Im2col",
        {
            {{{1, 3, 8, 2}, {1, 3, 8, 2}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
        },
        {
            {"ksizes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({3, 4})},
            {"strides", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1})},
            {"dilations", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1, 2})},
            {"padding_mode", Ops::Math::AnyValue::CreateFrom<std::string>("VALID")},
            {"pads", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({10})},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 1, 2, 24},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
