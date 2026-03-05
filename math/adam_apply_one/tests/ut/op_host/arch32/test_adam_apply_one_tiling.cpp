/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>

#include "log/log.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "math/adam_apply_one/op_host/arch32/adam_apply_one_tiling_arch32.h"

using namespace std;
using namespace ge;
using namespace gert;

class AdamApplyOneTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AdamApplyOneTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AdamApplyOneTilingTest TearDown" << std::endl;
    }
};

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_fp16)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND}
        },
        {
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_FLOAT16, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_bf16)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND}
        },
        {
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{16, 8, 375}, {16, 8, 375}}, ge::DT_BF16, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_small_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_medium_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_large_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 16, 1024, 1024}, {16, 16, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_all_core_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 32, 1024, 1024}, {32, 32, 1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_tail_block_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5000}, {5000}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_unaligned_fp32)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        {
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4095}, {4095}}, ge::DT_FLOAT, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_small_fp16)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND}
        },
        {
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_FLOAT16, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}

TEST_F(AdamApplyOneTilingTest, AdamApplyOne_tiling_test_small_bf16)
{
    optiling::AdamApplyOneCompileInfo compileInfo = {32, 245760};
    
    gert::TilingContextPara tilingContextPara(
        "AdamApplyOne",
        {
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND}
        },
        {
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BFDT16, ge::FORMAT_ND},
            {{{512}, {512}}, ge::DT_BF16, ge::FORMAT_ND}
        },
        &compileInfo);
    
    std::vector<size_t> expectWorkspaces;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", expectWorkspaces);
}
