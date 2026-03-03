/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * C CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_kernel/arch32/deepnorm_tilingdata.h"

using namespace std;
using namespace ge;

class DeepnormTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "DeepnormTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "DeepnormTiling TearDown" << std::endl;
    }
};

std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910B"}};

// 正常用例 - 3D 输入，归约最后1维
TEST_F(DeepnormTiling, deepnorm_3d_reduce_last_dim)
{
    struct DeepnormCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        },
        {
            {"alpha", 0.3f},
            {"epsilon", 1e-6f}
        },
        &compileInfo,
        32,     // number of cores
        262144, // ubsize
        4096);  // tiling. data size
    uint64_t expectTilingKey = 0;  // DEEPNORM_TPL_MODE_AR_FULLLOAD
    string expectTilingData = "24 2 4 1 0.3 1e-06 ";  // totalElements, a1Elements, reduceElements, a0Elements, alpha, epsilon
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 正常用例 - 4D 输入，归约最后2维
TEST_F(DeepnormTiling, deepnorm_4d_reduce_last2_dims)
{
    struct DeepnormCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4, 5}, {2, 3, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        },
        {
            {"alpha", 0.3f},
            {"epsilon", 1e-6f}
        },
        &compileInfo,
        32,     // number of cores
        262144, // ubsize
        4096);  // tiling data size
    uint64_t expectTilingKey = 0;  // DEEPNORM_TPL_MODE_AR_FULLLOAD
    string expectTilingData = "120 2 20 1 0.3 1e-06 ";  // totalElements, a1Elements, reduceElements, a0Elements, alpha, epsilon
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 异常用例 - alpha 超出范围
TEST_F(DeepnormTiling, deepnorm_exception_alpha_out_of_range)
{
    struct DeepnormCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        },
        {
            {"alpha", 1.5f},  // alpha 超出范围 [0, 1]
            {"epsilon", 1e-6f}
        },
        &compileInfo,
        32,     // number of cores
        262144, // ubsize
        4096);  // tiling data size
    uint64_t expectTilingKey = 0;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 异常用例 - epsilon 小于等于0
TEST_F(DeepnormTiling, deepnorm_exception_epsilon_invalid)
{
    struct DeepnormCompileInfo {
    } compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Deepnorm",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // x
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gx
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // gamma
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // beta
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // mean
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // rstd
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
        },
        {
            {"alpha", 0.3f},
            {"epsilon", 0.0f}  // epsilon 必须 > 0
        },
        &compileInfo,
        32,     // number of cores
        262144, // ubsize
        4096);  // tiling data size
    uint64_t expectTilingKey = 0;
    string expectTilingData = "";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}
