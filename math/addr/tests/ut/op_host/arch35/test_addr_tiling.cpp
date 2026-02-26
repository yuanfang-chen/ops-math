/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../op_host/arch35/addr_tiling.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class AddrTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "AddrTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "AddrTiling TearDown" << std::endl;
    }
};

TEST_F(AddrTiling, addr_tiling_success_float)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_fp16)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_bf16)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_int8)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_uint8)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_bool)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_BOOL, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_BOOL, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_x1_1d)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_x1_2d_broadcast_1)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{1, 3}, {1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_x1_2d_broadcast_2)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 1}, {4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_x1_2d_broadcast_3)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_beta_empty)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_alpha_empty)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_success_both_empty)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_dtype_mismatch)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_x1_empty)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_x2_empty)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_x3_empty)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_x2_not_1d)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_x3_not_1d)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_broadcast)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{5, 3}, {5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_x1_dim_not_1_or_2)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3, 2}, {4, 3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_1d_broadcast_mismatch)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_output_shape_mismatch)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{5, 3}, {5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(AddrTiling, addr_tiling_failed_unsupported_dtype)
{
    optiling::AddrCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "Addr",
        {
            {{{4, 3}, {4, 3}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{4, 3}, {4, 3}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}
