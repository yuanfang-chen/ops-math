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
#include "atvoss/elewise/elewise_tiling.h"
#include "../../../op_host/arch35/muls_tiling_arch35.h"

using namespace std;
using namespace ge;

class MulsTilingTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "MulsTilingTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "MulsTilingTest TearDown" << std::endl;
  }
};

TEST_F(MulsTilingTest, muls_test_tiling_001)
{
    Ops::Base::ElewiseCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Muls",
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},},
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},},
        {gert::TilingContextPara::OpAttr("value", Ops::Math::AnyValue::CreateFrom<float>(1.5))},
         &compileInfo);
    uint64_t expectTilingKey = 94882014736624;
    string expectTilingData = "64 4294967552 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}                