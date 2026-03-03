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
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class DeepnormInfershape : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "DeepnormInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "DeepnormInfershape TearDown" << std::endl;
    }
};

// 正常用例
TEST_F(DeepnormInfershape, deepnorm_infershape_test1_3d_reduce_last_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 1},  // mean
        {2, 3, 1},  // rstd
        {2, 3, 4},  // y
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(DeepnormInfershape, deepnorm_infershape_test2_4d_reduce_last2_dims)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 1, 1},  // mean
        {2, 3, 1, 1},  // rstd
        {2, 3, 4, 5},  // y
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 异常用例 - x 和 gx 形状不匹配
TEST_F(DeepnormInfershape, deepnorm_infershape_exception_x_gx_shape_mismatch)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx - 形状不匹配
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 1},  // mean
        {2, 3, 1},  // rstd
        {2, 3, 4},  // y
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// 异常用例 - gamma 和 beta 形状不匹配
TEST_F(DeepnormInfershape, deepnorm_infershape_exception_gamma_beta_shape_mismatch)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta - 形状不匹配
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 1},  // mean
        {2, 3, 1},  // rstd
        {2, 3, 4},  // y
    };
    ExecuteTestCase(infershapeContextContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// 异常用例 - gamma 和 x 维度数不匹配
TEST_F(DeepnormInfershape, deepnorm_infershape_exception_gamma_x_rank_mismatch)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma - 维度数不匹配
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 1},  // mean
        {2, 3, 1},  // rstd
        {2, 3, 4},  // y
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}
