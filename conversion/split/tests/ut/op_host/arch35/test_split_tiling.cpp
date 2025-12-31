/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../../split_v/op_host/arch35/split_v_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class SplitTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "SplitTilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "SplitTilingTest TearDown" << std::endl;
    }
};

TEST_F(SplitTilingTest, test_tiling_int32) {
    optiling::SplitVCompileInfo compileInfo;
    compileInfo.core_num = 64;
    compileInfo.ubSizePlatform = 262144;

    gert::TilingContextPara tilingContextPara("Split",
        {
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {"num_split", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
        },
        &compileInfo);

    uint64_t expectTilingKey = 2;
    string expectTilingData = "8192 70368744177672 1065353216 1065353216 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
