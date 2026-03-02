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
 * \file test_hard_swish_infershape.cpp
 * \brief test hard_swish infershape
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class HardSwishInfershape : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "HardSwishInfershape SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "HardSwishInfershape TearDown" << std::endl;
    }
};

// Test fp16 basic
TEST_F(HardSwishInfershape, hard_swish_infershape_fp16_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{4, 3, 4}, {4, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 3, 4},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test fp32 basic
TEST_F(HardSwishInfershape, hard_swish_infershape_fp32_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{1, 3, 4}, {1, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 3, 4},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 1D shape
TEST_F(HardSwishInfershape, hard_swish_infershape_1d_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 4D shape
TEST_F(HardSwishInfershape, hard_swish_infershape_4d_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4, 5},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test 8D shape (max dimension)
TEST_F(HardSwishInfershape, hard_swish_infershape_8d_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 2, 2, 2, 2, 2, 2, 2},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test large shape
TEST_F(HardSwishInfershape, hard_swish_infershape_large_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024, 1024},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test small shape (edge case)
TEST_F(HardSwishInfershape, hard_swish_infershape_small_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{1},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test non-aligned shape
TEST_F(HardSwishInfershape, hard_swish_infershape_non_aligned_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{33, 65}, {33, 65}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{33, 65},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
