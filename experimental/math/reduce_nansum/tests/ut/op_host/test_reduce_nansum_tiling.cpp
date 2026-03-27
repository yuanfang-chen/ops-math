/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "reduce_nansum_tiling.h"
#include "../../../op_kernel/reduce_nansum_tiling_data.h"
#include "../../../op_kernel/reduce_nansum_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class ReduceNansumTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "ReduceNansumTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "ReduceNansumTiling TearDown " << endl;
    }
};

TEST_F(ReduceNansumTiling, test_tiling_fp32_axes0_keepdim_true)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 3}, {1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 0);
    tilingContextPara.attrs.SetAttr("keepdims", 1);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp32_axes1_keepdim_true)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 1}, {2, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 1);
    tilingContextPara.attrs.SetAttr("keepdims", 1);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp32_axes_all_keepdim_true)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", -1);
    tilingContextPara.attrs.SetAttr("keepdims", 1);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp16_axes0_keepdim_true)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 3}, {1, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 0);
    tilingContextPara.attrs.SetAttr("keepdims", 1);

    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_bf16_axes1_keepdim_true)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{2, 1}, {2, 1}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 1);
    tilingContextPara.attrs.SetAttr("keepdims", 1);

    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp32_axes0_keepdim_false)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 0);
    tilingContextPara.attrs.SetAttr("keepdims", 0);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp32_axes1_keepdim_false)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 1);
    tilingContextPara.attrs.SetAttr("keepdims", 0);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp32_axes_all_keepdim_false)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", -1);
    tilingContextPara.attrs.SetAttr("keepdims", 0);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}

TEST_F(ReduceNansumTiling, test_tiling_fp32_large_shape)
{
    optiling::ReduceNansumCompileInfo compileInfo = {};
    gert::TilingContextPara tilingContextPara(
        "ReduceNansum",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 1024}, {1, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    // 设置属性
    tilingContextPara.attrs.SetAttr("axes", 0);
    tilingContextPara.attrs.SetAttr("keepdims", 1);

    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, "", expectWorkspaces);
}
