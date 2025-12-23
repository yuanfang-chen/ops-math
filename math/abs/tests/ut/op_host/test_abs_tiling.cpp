/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/abs_tiling_data.h"
#include "../../../op_kernel/abs_tiling_key.h"

using namespace std;
using namespace ge;

class AbsTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AbsTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AbsTiling TearDown" << std::endl;
    }
};

std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910B"}};

TEST_F(AbsTiling, abs_tiling_float_001)
{
    struct AbsCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara("Abs",
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                },
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                },
                                                {
                                                    /* attrs */ 
                                                },
                                                &compileInfo);
    uint64_t expectTilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_FLOAT);
    string expectTilingData = "256 8 ";
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AbsTiling, abs_tiling_float16_002)
{
    struct AbsCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara("Abs",
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                },
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                },
                                                {
                                                    /* attrs */ 
                                                },
                                                &compileInfo);
    uint64_t expectTilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_FLOAT16);
    string expectTilingData = "256 8 ";
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AbsTiling, abs_tiling_int32_003)
{
    struct AbsCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara("Abs",
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                },
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
                                                },
                                                {
                                                    /* attrs */ 
                                                },
                                                &compileInfo);
    uint64_t expectTilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_INT32);
    string expectTilingData = "256 8 ";
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AbsTiling, abs_tiling_int64_004)
{
    struct AbsCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara("Abs",
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_INT64, ge::FORMAT_ND},
                                                },
                                                {
                                                    {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_INT64, ge::FORMAT_ND},
                                                },
                                                {
                                                    /* attrs */ 
                                                },
                                                &compileInfo);
    uint64_t expectTilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_INT64);
    string expectTilingData = "256 8 ";
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AbsTiling, abs_tiling_different_shapes_005)
{
    struct AbsCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara("Abs",
                                                {
                                                    {{{128, 64}, {128, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                },
                                                {
                                                    {{{128, 64}, {128, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                },
                                                {
                                                    /* attrs */ 
                                                },
                                                &compileInfo);
    uint64_t expectTilingKey = GET_TPL_TILING_KEY(ABS_TPL_SCH_MODE_FLOAT);
    string expectTilingData = "8192 8 ";
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

