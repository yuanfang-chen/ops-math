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
#include "../../../../op_host/arch35/strided_slice_grad_tiling_arch35.h"

using namespace std;
using namespace ge;

class StridedSliceGradTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "StridedSliceGradTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "StridedSliceGradTiling TearDown" << std::endl;
    }
};

TEST_F(StridedSliceGradTiling, StridedSliceGrad_test_tiling_001)
{
    optiling::StridedSliceGradCompileInfo compileInfo = {64, 253952};
    int32_t begin = 0;
    int32_t end = 0;
    int32_t strides = 0;

    gert::TilingContextPara tilingContextPara(
        "StridedSliceGrad",
        {
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, &begin},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, &end},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, &strides},
            {{{-1,-1}, {-1,-1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{1,128}, {1,128}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("begin_mask", Ops::Math::AnyValue::CreateFrom<int32_t>(0)),
            gert::TilingContextPara::OpAttr("end_mask", Ops::Math::AnyValue::CreateFrom<int32_t>(0)),
            gert::TilingContextPara::OpAttr("ellipsis_mask", Ops::Math::AnyValue::CreateFrom<int32_t>(2)),
            gert::TilingContextPara::OpAttr("new_axis_mask", Ops::Math::AnyValue::CreateFrom<int32_t>(0)),
            gert::TilingContextPara::OpAttr("shrink_axis_mask", Ops::Math::AnyValue::CreateFrom<int32_t>(2)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1001;
    string expectTilingData =
        "1 2 1 4294967297 1090715534753793 35184372088832 0 0 0 0 4294967297 1 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 1 0 2 1 0 "
        "1 "
        "0 0 1 1 0 0 1 2 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
        "0 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
        "0 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}