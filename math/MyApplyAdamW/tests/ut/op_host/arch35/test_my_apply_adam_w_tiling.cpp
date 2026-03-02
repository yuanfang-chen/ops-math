/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_my_apply_adam_w_tiling.cpp
 * \brief MyApplyAdamW tiling unit tests
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/my_apply_adam_w_tiling_arch35.h"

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

// L0-001: 基础更新 fp32
TEST_F(MyApplyAdamWTiling, tiling_fp32_basic)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};  // 24核, 128KB UB
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // var
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // m
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // v
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // grad
        },
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // var out
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // m out
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},  // v out
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;  // fp32
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// L0-002: 基础更新 fp16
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
    uint64_t expectTilingKey = 0;  // fp16
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// L0-003: 基础更新 bf16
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
    uint64_t expectTilingKey = 2;  // bf16
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// L2-001: lr <= 0 异常测试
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
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.0f)),  // lr = 0
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-002: lr < 0 异常测试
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
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(-0.001f)),  // lr < 0
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-003: beta1 超范围 (beta1 = 1.0)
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
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(1.0f)),  // beta1 = 1.0
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-004: beta1 超范围 (beta1 < 0)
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
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(-0.1f)),  // beta1 < 0
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-007: epsilon <= 0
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
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(0.0f)),  // epsilon = 0
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-009: weight_decay < 0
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
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(-0.01f)),  // weight_decay < 0
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-010: var 与 m shape 不一致
TEST_F(MyApplyAdamWTiling, tiling_exception_shape_mismatch_var_m)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},    // var
            {{{2048}, {2048}}, ge::DT_FLOAT, ge::FORMAT_ND},    // m (不同 shape)
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},    // v
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},    // grad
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
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// L2-014: var 与 m dtype 不一致
TEST_F(MyApplyAdamWTiling, tiling_exception_dtype_mismatch_var_m)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // var fp32
            {{{1024}, {1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},    // m fp16 (不同 dtype)
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // v
            {{{1024}, {1024}}, ge::DT_FLOAT, ge::FORMAT_ND},      // grad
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
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// 大规模数据测试
TEST_F(MyApplyAdamWTiling, tiling_large_shape)
{
    optiling::MyApplyAdamWCompileInfo compileInfo = {24, 128 * 1024};
    gert::TilingContextPara tilingContextPara(
        "MyApplyAdamW",
        {
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4096, 1024}, {4096, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("lr", Ops::Math::AnyValue::CreateFrom<float>(0.001f)),
            gert::TilingContextPara::OpAttr("beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)),
            gert::TilingContextPara::OpAttr("beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)),
            gert::TilingContextPara::OpAttr("epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)),
            gert::TilingContextPara::OpAttr("weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}