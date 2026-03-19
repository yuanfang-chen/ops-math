/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * 目的：Tiling 单测，检查 key 与 workspace。
 * 原因：验证 Host 侧 tiling 输出是否可用。
 * 时间：2026-01-23。
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/div_mod_tiling_data.h"

using namespace std;
using namespace ge;

class DivModTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "DivModTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "DivModTiling TearDown" << std::endl;
    }
};

std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910B"}};

TEST_F(DivModTiling, div_mod_fp32)
{
    struct DivModCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "DivMod",
        {
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            /* attrs */
        },
        &compileInfo);
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(DivModTiling, div_mod_fp16)
{
    struct DivModCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "DivMod",
        {
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 2, 8, 16}, {1, 2, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            /* attrs */
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {1024 * 1024 * 16};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}
