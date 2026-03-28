/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class AtanhInfershape : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "AtanhInfershape SetUp" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AtanhInfershape TearDown" << std::endl;
    }
};

TEST_F(AtanhInfershape, atanh_infershape_test_basic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Atanh",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(AtanhInfershape, atanh_infershape_test_1d)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Atanh",
        {
            {{{128}, {128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {128},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(AtanhInfershape, atanh_infershape_test_dynamic)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Atanh",
        {
            {{{1, -1, -1, 64}, {1, -1, -1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, -1, -1, 64},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
