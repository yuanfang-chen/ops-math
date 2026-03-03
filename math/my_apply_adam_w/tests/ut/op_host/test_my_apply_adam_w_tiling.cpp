/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/my_apply_adam_w_tiling.h"

using namespace std;

class MyApplyAdamWTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyApplyAdamWTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyApplyAdamWTiling TearDown" << std::endl;
    }
};

TEST_F(MyApplyAdamWTiling, tiling_fp32_basic)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_fp16_basic)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F16;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_bf16_basic)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_B16;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_lr_zero)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.0f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_lr_negative)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(-0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_beta1_one)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(1.0f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_beta1_negative)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(-0.1f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_epsilon_zero)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(0.0f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_weight_decay_negative)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(-0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_shape_mismatch_var_m)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2048}, {2048}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_exception_dtype_mismatch_var_m)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_SMALL_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_medium_shape)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8192}, {8192}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_MEDIUM_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyApplyAdamWTiling, tiling_large_shape)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1048576}, {1048576}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = optiling::TILING_KEY_LARGE_F32;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}