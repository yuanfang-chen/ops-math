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
 * \file test_hard_swish_perf.cpp
 * \brief hard_swish performance regression tests for Phase 3
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class HardSwishPerfTest : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "HardSwishPerfTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "HardSwishPerfTest TearDown" << std::endl;
    }
};

// Test large shapes (typical for production)
TEST_F(HardSwishPerfTest, hard_swish_perf_large_test) {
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

// Test memory-bound shapes
TEST_F(HardSwishPerfTest, hard_swish_perf_memory_bound_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{32, 32}, {32, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{32, 32},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test pipeline friendly shapes
TEST_F(HardSwishPerfTest, hard_swish_perf_pipeline_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{8192}, {8192}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{8192},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Test very large shape for stress testing
TEST_F(HardSwishPerfTest, hard_swish_perf_stress_test) {
    gert::InfershapeContextPara infershapeContextPara("HardSwish",
                                                      {
                                                        {{{2048, 2048}, {2048, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      }
                                                     );
    std::vector<std::vector<int64_t>> expectOutputShape = {{2048, 2048},};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
