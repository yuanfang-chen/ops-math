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
 * \file test_reduce_sum_without_none_tiling.cpp
 * \brief dynamic tiling test of reduce_sum_without_none
 */

#include <iostream>

#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../op_host/reduce_sum_without_none_tiling.h"

class ReduceSumWithoutNoneTiling : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "ReduceSumWithoutNoneTiling SetUp" << std::endl;
    }

    static void TearDownTestCase() {
        std::cout << "ReduceSumWithoutNoneTiling TearDown" << std::endl;
    }
};

struct ReduceSumWithoutNoneCompileInfo {
    uint32_t coreNum = 64;
    uint64_t ubSizePlatForm = 262144;
};

// 测试基础 shape (1D) - FP32
TEST_F(ReduceSumWithoutNoneTiling, reduce_sum_without_none_test_tiling_case0) 
{
    ReduceSumWithoutNoneCompileInfo compileInfo = {64, 262144};
    
    // 创建 axes 输入张量数据（注意：必须使用 static 或全局变量，因为 constValue 是指针）
    static const std::vector<int32_t> axesData = {0};
    
    gert::TilingContextPara tilingContextPara(
        "ReduceSumWithoutNone",
        {
            {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, const_cast<int32_t*>(axesData.data())},  // axes 作为常量输入
        },
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo,
        64,  // coreNum
        262144,  // ubSize
        8192);  // tilingDataSize - 增加到 8KB
    
    // 添加 keep_dims 属性
    tilingContextPara.attrs_.push_back(
        gert::TilingContextPara::OpAttr("keep_dims", Ops::Math::AnyValue::CreateFrom(false)));
    
    // 执行测试用例，验证 Tiling 功能
    std::cout << "[DEBUG] Test case 0: Starting ExecuteTestCase..." << std::endl;
    // 只验证返回值和 tiling key，不检查 tiling data 内容
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{});
    std::cout << "[DEBUG] Test case 0: ExecuteTestCase completed successfully" << std::endl;
}

// 测试基础 shape (2D) - FP32
TEST_F(ReduceSumWithoutNoneTiling, reduce_sum_without_none_test_tiling_case1) 
{
    ReduceSumWithoutNoneCompileInfo compileInfo = {64, 262144};
    
    // 创建 axes 输入张量数据（注意：必须使用 static 或全局变量）
    static const std::vector<int32_t> axesData = {1};
    
    gert::TilingContextPara tilingContextPara(
        "ReduceSumWithoutNone",
        {
            {{{10, 20}, {10, 20}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, const_cast<int32_t*>(axesData.data())},  // axes 作为常量输入
        },
        {
            {{{10}, {10}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo,
        64,  // coreNum
        262144,  // ubSize
        8192);  // tilingDataSize
    
    // 添加 keep_dims 属性
    tilingContextPara.attrs_.push_back(
        gert::TilingContextPara::OpAttr("keep_dims", Ops::Math::AnyValue::CreateFrom(false)));
    
    // 执行测试用例，验证 Tiling 功能
    std::cout << "[DEBUG] Test case 1: Starting ExecuteTestCase..." << std::endl;
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{});
    std::cout << "[DEBUG] Test case 1: ExecuteTestCase completed successfully" << std::endl;
}

// 测试基础 shape (3D) - FP16
TEST_F(ReduceSumWithoutNoneTiling, reduce_sum_without_none_test_tiling_case2) 
{
    ReduceSumWithoutNoneCompileInfo compileInfo = {64, 262144};
    
    // 创建 axes 输入张量数据（注意：必须使用 static 或全局变量）
    static const std::vector<int32_t> axesData = {2};
    
    gert::TilingContextPara tilingContextPara(
        "ReduceSumWithoutNone",
        {
            {{{5, 10, 20}, {5, 10, 20}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, const_cast<int32_t*>(axesData.data())},  // axes 作为常量输入
        },
        {
            {{{5, 10}, {5, 10}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo,
        64,  // coreNum
        262144,  // ubSize
        8192);  // tilingDataSize
    
    // 添加 keep_dims 属性
    tilingContextPara.attrs_.push_back(
        gert::TilingContextPara::OpAttr("keep_dims", Ops::Math::AnyValue::CreateFrom(false)));
    
    // 执行测试用例，验证 Tiling 功能
    std::cout << "[DEBUG] Test case 2: Starting ExecuteTestCase..." << std::endl;
    // FP16 dtype 对应 tilingKey = 100
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 100, std::vector<size_t>{});
    std::cout << "[DEBUG] Test case 2: ExecuteTestCase completed successfully" << std::endl;
}
