/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, either express or implied,
 * INCLUDING BUT NOT LIMITED TO non-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "norm/my_rms_norm/op_host/arch32/my_rms_norm_tiling_arch32.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using MyRmsNormTilingData = MyRmsNormNs::MyRmsNormTilingData;

class MyRmsNormTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyRmsNormTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyRmsNormTilingTest TearDown" << std::endl;
    }
};

TEST_F(MyRmsNormTilingTest, test_tiling_fp16_2d_small)
{
    optiling::MyRmsNormCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara(
        "MyRmsNorm",
        {
            {{{2, 1024}, {2, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{2, 1024}, {2, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);

    uint64_t expectTilingKey = 1315860;
    string expectTilingData = "2048 2 1024 1024 1 421536725211677 8589934656 4294967 0 1315860";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MyRmsNormTilingTest, test_tiling_fp32_2d_small)
{
    optiling::MyRmsNormCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara(
        "MyRmsNorm",
        {
            {{{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    uint64_t expectTilingKey = 1973790;
    string expectTilingData = "2048 2 1024 1024 1 421536725211677 8589934656 4294967 0 1973790";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MyRmsNormTilingTest, test_tiling_fp16_3d_llm)
{
    optiling::MyRmsNormCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara(
        "MyRmsNorm",
        {
            {{{2, 512, 1024}, {2, 512, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{2, 512, 1024}, {2, 512, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);

    uint64_t expectTilingKey = 1315860;
    string expectTilingData = "1048576 1024 512 1024 1 421536725211677 8589934656 1024 1024 512 64 2 0";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MyRmsNormTilingTest, test_tiling_fp16_large_batch)
{
    optiling::MyRmsNormCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara(
        "MyRmsNorm",
        {
            {{{128, 1024}, {128, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{128, 1024}, {128, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);

    uint64_t expectTilingKey = 1315860;
    string expectTilingData = "131072 128 1024 1024 1 421536725211677 8589934656 1024 1024 64 64 2 2 0  ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MyRmsNormTilingTest, test_tiling_fp16_4d)
{
    optiling::MyRmsNormCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara(
        "MyRmsNorm",
        {
            {{{2, 4, 128, 1024}, {2, 4, 128, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{2, 4, 128, 1024}, {2, 4, 128, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);

    uint64_t expectTilingKey = 1315860;
    string expectTilingData =
        "1048576 1024 512 1024 4 128 213  1 421536725211677 8589934656 1024 1024 512 1024 64 64 2 2 0";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
