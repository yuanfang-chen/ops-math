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
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class PadV3TilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "PadV3TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "PadV3TilingTest TearDown" << std::endl;
    }
};

TEST_F(PadV3TilingTest, pad_v3_tiling_test_001)
{
    struct UtPadV3CompileInfo{
        int64_t coreNum = 64;
        int64_t ubSize = 253952;
    };
    UtPadV3CompileInfo compileInfo = {64, 253952};

    gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
    gert::StorageShape padShape = {{2, 3}, {2, 3}};
    int pad_value[2] = {3, 4};

    gert::TilingContextPara tilingContextPara(
        "PadV3",
        {
            {xShape, ge::DT_INT32, ge::FORMAT_ND}, 
            {padShape, ge::DT_INT32, ge::FORMAT_ND, true, pad_value},
            {padShape, ge::DT_INT32, ge::FORMAT_ND, true, pad_value}
        },
        {{{{2, 3, 4}, {2, 3, 4}}, ge::DT_INT32, ge::FORMAT_ND},},
        &compileInfo);
    uint64_t expectTilingKey = 8;
    string expectTilingData = "64 4294967552 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}