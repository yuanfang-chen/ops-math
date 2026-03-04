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
 * \file test_my_apply_adamw_infershape.cpp
 * \brief MyApplyAdamw InferShape UT 测试
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class MyApplyAdamwInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyApplyAdamwInfershapeTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyApplyAdamwInfershapeTest TearDown" << std::endl;
    }
};

/**
 * 测试用例：FP32 基础 shape 推导
 * 输入: [32, 4, 4, 4]
 * 输出: 3 个 shape 均为 [32, 4, 4, 4]
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_fp32_basic)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            // 4 个输入张量
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            // 3 个输出张量
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    // 期望输出 shape：3 个输出均与输入相同
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {32, 4, 4, 4},
        {32, 4, 4, 4},
        {32, 4, 4, 4},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：FP16 shape 推导
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_fp16_basic)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {16, 4, 4, 4},
        {16, 4, 4, 4},
        {16, 4, 4, 4},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：BF16 shape 推导
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_bf16_basic)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 4, 4, 4},
        {8, 4, 4, 4},
        {8, 4, 4, 4},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：1D shape 推导
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_1d_tensor)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024},
        {1024},
        {1024},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：2D shape 推导
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_2d_tensor)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1024, 1024},
        {1024, 1024},
        {1024, 1024},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：高维 shape 推导（5D）
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_5d_tensor)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6}, {2, 3, 4, 5, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4, 5, 6},
        {2, 3, 4, 5, 6},
        {2, 3, 4, 5, 6},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：动态 shape 推导
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_dynamic_shape)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{-1, 4, 4, 4}, {-1, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, 4, 4, 4}, {-1, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, 4, 4, 4}, {-1, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, 4, 4, 4}, {-1, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, 4, 4, 4},
        {-1, 4, 4, 4},
        {-1, 4, 4, 4},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：全动态 shape 推导
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_fully_dynamic_shape)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1},
        {-1},
        {-1},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

/**
 * 测试用例：标量 shape 推导（1D with size 1）
 */
TEST_F(MyApplyAdamwInfershapeTest, infershape_scalar_tensor)
{
    gert::InfershapeContextPara infershapeContextPara("MyApplyAdamw",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1},
        {1},
        {1},
    };

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}