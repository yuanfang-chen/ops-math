/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "../../../op_host/real_tiling.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

class RealTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "RealTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "RealTiling TearDown" << std::endl;
  }
};

struct RealCompileInfo {
    int32_t totalCoreNum = 30;
    uint64_t ubSizePlatForm = 0;
    optiling::NpuArch npuArch = optiling::NpuArch::DAV_2201;
};

// Test case for complex32 -> float16
TEST_F(RealTiling, test_real_complex32) {
    RealCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Real",
        {
            {{{16, 16}, {16, 16}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1; // COMPLEX32_MODE
    // New tiling format with aligned parameters
    // totalLength=256, usedCoreNum=8, numOfPerCore=256 (aligned), numOfTailCore=32
    // ubOneLoopNum, loopOfPerCore, perOfPerCore, tailOfPerCore, loopOfTailCore, perOfTailCore, tailOfTailCore
    string expectTilingData = "8 262144 256 8 256 256 1 256 0 32 1 32 0 1 ";
    std::vector<size_t> expectWorkspaces = {16777216}; // RESERVED_WORKSPACE = 16MB
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test case for complex64 -> float
TEST_F(RealTiling, test_real_complex64) {
    RealCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Real",
        {
            {{{16, 16}, {16, 16}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 2; // COMPLEX64_MODE
    string expectTilingData = "8 262144 256 8 256 256 1 256 0 32 1 32 0 2 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test case for float16 -> float16 (identity)
TEST_F(RealTiling, test_real_float16) {
    RealCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Real",
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 4; // FLOAT16_MODE
    string expectTilingData = "8 262144 256 8 256 256 1 256 0 32 1 32 0 4 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test case for float -> float (identity)
TEST_F(RealTiling, test_real_float) {
    RealCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Real",
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 5; // FLOAT_MODE
    string expectTilingData = "8 262144 256 8 256 256 1 256 0 32 1 32 0 5 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test case with larger shape (multi-core scenario)
TEST_F(RealTiling, test_real_complex64_large) {
    RealCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Real",
        {
            {{{128, 128}, {128, 128}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {
            {{{128, 128}, {128, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 2; // COMPLEX64_MODE
    // totalLength=16384, usedCoreNum=8, numOfPerCore=2048 (aligned), numOfTailCore=2048
    string expectTilingData = "8 262144 16384 8 2048 2048 1 2048 0 2048 1 2048 0 2 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test case for small shape
TEST_F(RealTiling, test_real_complex32_small) {
    RealCompileInfo compileInfo = {8, 262144};
    gert::TilingContextPara tilingContextPara(
        "Real",
        {
            {{{4, 4}, {4, 4}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {
            {{{4, 4}, {4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1; // COMPLEX32_MODE
    // totalLength=16, usedCoreNum=1 (since < CORE_MINEST_NUM), numOfPerCore=16, numOfTailCore=16
    string expectTilingData = "8 262144 16 1 16 16 1 16 0 16 1 16 0 1 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
