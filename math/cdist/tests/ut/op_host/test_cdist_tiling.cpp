/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "../../../op_host/arch35/cdist_tiling_arch35.h"
#include "../../../op_kernel/cdist_tiling_data.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

struct CdistCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

class CdistTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "CdistTiling SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "CdistTiling TearDown " << endl;
    }
};

TEST_F(CdistTiling, cdist_test_normal_case)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 8}, {4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_small_m_case)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 4, 4}, {2, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_float16_dtype)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 8}, {4, 8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_single_batch)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{1, 8, 16}, {1, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 8, 16}, {1, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 8, 8}, {1, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_large_batch)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{16, 8, 16}, {16, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 8, 16}, {16, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16, 8, 8}, {16, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_check_params_fail_x1_dim)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_check_params_fail_x2_dim)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_check_params_fail_output_dim)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 16}, {4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_check_params_fail_last_dim_mismatch)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 32}, {4, 8, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 8}, {4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_merge_batch_axis_fail)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 8, 16}, {2, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 8}, {4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_large_m_normal_tiling)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{2, 4, 256}, {2, 4, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4, 256}, {2, 4, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 4, 4}, {2, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_3d_batch)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{2, 3, 4, 16}, {2, 3, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 16}, {2, 3, 4, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3, 4, 4}, {2, 3, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_bf16_dtype)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 8}, {4, 8, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_check_params_fail_y_dim)
{
    CdistCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 4, 8}, {4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(CdistTiling, cdist_test_p_zero)
{
    CdistCompileInfo compileInfo = {8, 262144};
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back(gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue(0.0f)));
    gert::TilingContextPara tilingContextPara(
        "Cdist",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 8}, {4, 8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        attrs, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}
