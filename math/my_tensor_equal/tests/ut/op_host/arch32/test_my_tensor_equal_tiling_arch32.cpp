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
 * \file test_my_tensor_equal_tiling_arch32.cpp
 * \brief UT test for MyTensorEqual tiling (arch32)
 */

#include <iostream>
#include <gtest/gtest.h>
#include "../../../../op_host/arch32/my_tensor_equal_tiling_arch32.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class MyTensorEqualTilingTest : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "MyTensorEqualTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "MyTensorEqualTilingTest TearDown" << std::endl;
    }
};

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_normal_float)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{12, 12}, {12, 12}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{12, 12}, {12, 12}}, ge::DT_FLOAT, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 121;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_normal_float16)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 121;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_empty_tensor)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 101;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_different_shape)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 111;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_single_element)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 121;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_large_tensor)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 121;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_8dim_tensor)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 121;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MyTensorEqualTilingTest, my_tensor_equal_test_int32)
{
    optiling::MyTensorEqualCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "MyTensorEqual",
    {
        {{{128, 128}, {128, 128}}, ge::DT_INT32, ge::FORMAT_ND},
        {{{128, 128}, {128, 128}}, ge::DT_INT32, ge::FORMAT_ND},
    },
    {
        {{{ 1 }, { 1 } }, ge::DT_BOOL, ge::FORMAT_ND},
    }, 
    &compileInfo);
    uint64_t expectTilingKey = 121;
    std::vector<size_t> expectWorkspaces = {32};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}
