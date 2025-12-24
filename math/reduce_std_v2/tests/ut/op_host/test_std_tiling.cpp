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
#include "../../../op_host/arch35/reduce_std_v2_tiling_arch35.h"

using namespace std;
using namespace ge;

class StdTiling : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "StdTiling SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "StdTiling TearDown" << std::endl;
  }
};

TEST_F(StdTiling, std_test_tiling_001)
{
    optiling::ReduceVarCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara("Eye",
        {{{{64, 10240}, {64, 10240}}, ge::DT_FLOAT16, ge::FORMAT_ND},},
        {{{{64, 1}, {64, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        {{{64, 1}, {64, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},},
        {
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1})),
            gert::TilingContextPara::OpAttr("correction", Ops::Math::AnyValue::CreateFrom<int64_t>(8)),
            gert::TilingContextPara::OpAttr("keepdim", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("is_mean_out", Ops::Math::AnyValue::CreateFrom<bool>(true))
        },
        &compileInfo);
    uint64_t expectTilingKey = 1001;
    string expectTilingData = "1 1 1 1 8 8 1 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}    