/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_my_apply_adamw_tiling.cpp
 * \brief MyApplyAdamw Tiling UT 测试
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

// 定义 CompileInfo 结构体（与 my_apply_adamw_tiling.cpp 中一致）
struct MyApplyAdamwCompileInfo {
    uint32_t coreNum = 64;
    uint64_t ubSize = 262144;
};

class MyApplyAdamwTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyApplyAdamwTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyApplyAdamwTilingTest TearDown" << std::endl;
    }
};

/**
 * 测试用例：FP32 基础功能 Tiling
 * Shape: [32, 4, 4, 4] = 2048 元素
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_fp32_basic)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            // 4 个输入张量：var, grad, exp_avg, exp_avg_sq
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            // 3 个输出张量：var_out, exp_avg_out, exp_avg_sq_out
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            // 6 个属性参数
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, EMPTY_EXPECT_TILING_DATA, {0});
}

/**
 * 测试用例：FP16 基础功能 Tiling
 * Shape: [16, 4, 4, 4] = 1024 元素
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_fp16_basic)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 4, 4, 4}, {16, 4, 4, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 1, EMPTY_EXPECT_TILING_DATA, {0});
}

/**
 * 测试用例：BF16 基础功能 Tiling
 * Shape: [8, 4, 4, 4] = 512 元素
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_bf16_basic)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 4, 4, 4}, {8, 4, 4, 4}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 2, EMPTY_EXPECT_TILING_DATA, {0});
}

/**
 * 测试用例：大 Shape FP32
 * Shape: [1024, 1024] = 1048576 元素
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_fp32_large_shape)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-4f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(0.01f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(1000)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, EMPTY_EXPECT_TILING_DATA, {0});
}

/**
 * 测试用例：1D Shape
 * Shape: [1024] = 1024 元素
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_1d_shape)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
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
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, EMPTY_EXPECT_TILING_DATA, {0});
}

/**
 * 测试用例：不支持的数据类型 - INT32
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_unsupported_dtype_int32)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/**
 * 测试用例：输入 shape 不一致
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_mismatched_shapes)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 5}, {32, 4, 4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},  // 不同的 shape
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/**
 * 测试用例：无效的学习率（<= 0）
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_invalid_lr)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(0.0f)},  // 无效值
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/**
 * 测试用例：无效的 beta1（>= 1）
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_invalid_beta1)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(1.0f)},  // 无效值
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/**
 * 测试用例：无效的 beta2（>= 1）
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_invalid_beta2)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(1.0f)},  // 无效值
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/**
 * 测试用例：无效的 epsilon（<= 0）
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_invalid_epsilon)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(0.0f)},  // 无效值
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

/**
 * 测试用例：无效的 step（< 1）
 * 期望返回 GRAPH_FAILED
 */
TEST_F(MyApplyAdamwTilingTest, test_tiling_failed_invalid_step)
{
    MyApplyAdamwCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("MyApplyAdamw",
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{32, 4, 4, 4}, {32, 4, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"learning_rate", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)},
            {"beta1", Ops::Math::AnyValue::CreateFrom<float>(0.9f)},
            {"beta2", Ops::Math::AnyValue::CreateFrom<float>(0.999f)},
            {"epsilon", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)},
            {"weight_decay", Ops::Math::AnyValue::CreateFrom<float>(1e-2f)},
            {"step", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},  // 无效值
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}