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
 * \file test_depth_to_space_tiling.cpp
 * \brief Unit tests for SpaceToDepth tiling
 */
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

#include "../../../../op_host/arch35/space_to_depth_tiling_arch35.h"

using namespace std;
using namespace ge;

class SpaceToDepthTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SpaceToDepthTiling SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "SpaceToDepthTiling TearDown" << std::endl;
    }
};

// Test case 1: NHWC format with DCR mode (default scenario)
// Input shape: [1, 2, 2, 8], block_size=2
// Output shape: [1, 4, 4, 2]
TEST_F(SpaceToDepthTiling, test_nhwc_dcr_float16_success_001)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    gert::TilingContextPara tilingContextPara(
        "SpaceToDepth",
        {
            {{{1, 20, 20, 1}, {1, 20, 20, 1}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
        },
        {
            {{{1, 10, 10, 4}, {1, 10, 10, 4}}, ge::DT_FLOAT16, ge::FORMAT_NHWC},
        },
        {gert::TilingContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::TilingContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))},
        &compileInfo);
    // TODO: Update these values after running the test to get actual tiling results
    uint64_t expectTilingKey = 10001;
    string expectTilingData = "4 0 0 0 0 0 0 7 64 16 253952 1 0 0 0 0 0 0 0 10 2 10 2 0 0 0 0 10 10 2 2 0 0 0 0 0 2 1 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 -1 0 0 0 0 0 1 3 2 4 1 1 0 2 10 2 1 10 10 2 2 1 0 2 10 2 1 0 10 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 2 10 2 1 0 10 2 2 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
