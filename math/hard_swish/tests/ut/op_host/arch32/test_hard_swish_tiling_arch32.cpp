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
 * \file test_hard_swish_tiling_arch32.cpp
 * \brief hard_swish tiling test for Phase 2
 */

#include "../../../../op_host/arch32/hard_swish_tiling_arch32.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class HardSwishTilingTest : public testing::Test {
    protected:
     static void SetUpTestCase()
     {
         std::cout << "HardSwishTilingTest SetUp" << std::endl;
     }

     static void TearDownTestCase()
     {
         std::cout << "HardSwishTilingTest TearDown" << std::endl;
     }
};

// Test fp16 basic
TEST_F(HardSwishTilingTest, test_tiling_fp16_basic)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{4, 3, 4}, {4, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{4, 3, 4}, {4, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "48 1 0 ");
}

// Test fp32 basic
TEST_F(HardSwishTilingTest, test_tiling_fp32_basic)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "1024 2 0 ");
}

// Test fp16 large shape
TEST_F(HardSwishTilingTest, test_tiling_fp16_large)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "1048576 64 0 ");
}

// Test fp32 large shape
TEST_F(HardSwishTilingTest, test_tiling_fp32_large)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{2048, 2048}, {2048, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{2048, 2048}, {2048, 2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "4194304 64 0 ");
}

// Test fp16 small shape
TEST_F(HardSwishTilingTest, test_tiling_fp16_small)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "1 1 0 ");
}

// Test fp32 small shape
TEST_F(HardSwishTilingTest, test_tiling_fp32_small)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "1 1 0 ");
}

// Test fp16 4D shape
TEST_F(HardSwishTilingTest, test_tiling_fp16_4d)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "120 1 0 ");
}

// Test fp32 4D shape
TEST_F(HardSwishTilingTest, test_tiling_fp32_4d)
{
    optiling::HardSwishCompileInfo compileInfo = {64, 196608};
    gert::TilingContextPara tilingContextPara("HardSwish",
                                              {
                                                {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "120 1 0 ");
}
