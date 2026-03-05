/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You can not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class MyRmsNormInfershape : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyRmsNormInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyRmsNormInfershape TearDown" << std::endl;
    }
};

TEST_F(MyRmsNormInfershape, my_rms_norm_infershape_2d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyRmsNorm",
        {
            {{{2, 1024}, {2, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MyRmsNormInfershape, my_rms_norm_infershape_3d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyRmsNorm",
        {
            {{{2, 512, 1024}, {2, 512, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 512, 1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MyRmsNormInfershape, my_rms_norm_infershape_4d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyRmsNorm",
        {
            {{{2, 4, 128, 1024}, {2, 4, 128, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 4, 128, 1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MyRmsNormInfershape, my_rms_norm_infershape_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyRmsNorm",
        {
            {{{4, 2048}, {4, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048}, {2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 2048}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MyRmsNormInfershape, my_rms_norm_infershape_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "MyRmsNorm",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
