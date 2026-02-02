/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file test_dynamic_partition_tiling_ascendc.cpp
 * \brief dynamic_partition tiling ut test
 */

#include <gtest/gtest.h>

#include <iostream>
#include <vector>

#include "../../../op_host/dynamic_partition_tiling.h"
#include "common/utils/ut_op_util.h"
#include "../../../../../built-in/tests/ut/op_tiling_test/common_unittest.h"
#include "experiment_ops.h"
#include "register/op_tiling_registry.h"
#include "../../../../../built-in/tests/ut/op_tiling_test/test_common.h"
#include "../../../../../built-in/tests/ut/op_tiling_test/test_cube_util.h"

using namespace ge;
using namespace ut_util;

class DynamicPartitionTiling : public testing::Test
{
protected:
    static void SetUpTestCase() { std::cout << "DynamicPartitionTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DynamicPartitionTiling TearDown" << std::endl; }
};

namespace DynPartUT
{
static void InitPlatForm(fe::PlatFormInfos &platformInfo, map<string, string> &socInfos,
                         map<string, string> &aicoreSpec, map<string, string> &intrinsics)
{
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, 
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);

    platformInfo.Init();
}

static string TilingData2Str(const gert::TilingData *tilingData)
{
    auto data = tilingData->GetData();
    string result;
    for (size_t i = 0; i < tilingData->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t *>(data)[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

static string DynamicPartitionTilingRt20(gert::StorageShape &xShpae, gert::StorageShape &shape,
                                         gert::StorageShape &yShape)
{
    fe::PlatFormInfos platformInfo;
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    InitPlatForm(platformInfo, socInfos, aicoreSpec, intrinsics);

    // compile info
    optiling::DynPart::DynamicPartitionCompileInfo compileInfo;
    compileInfo.isAscendC = true;
    compileInfo.coreNum = 64U;
    compileInfo.ubSize = 245760U;
    compileInfo.clSize = 256U;
    compileInfo.blockSize = 32U;

    std::string opType("DynamicPartition");
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;
    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(16 * 1024 * 1024);
    auto wsSize = reinterpret_cast<gert::ContinuousVector *>(workspaceSizeHoler.get());
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(2, 1)
                      .IrInstanceNum({1, 1})
                      .InputShapes({&xShpae, &shape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char *>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(wsSize)
                      .Build();

    gert::TilingContext *tilingContext = holder.GetContext<gert::TilingContext>();
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    // workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);

    return TilingData2Str(tilingContext->GetRawTilingData());
}
}  // namespace DynPartUT

// merge axis
TEST_F(DynamicPartitionTiling, DynamicPartitionTiling_001)
{
    gert::StorageShape xShape = {{2, 3, 20, 1000}, {2, 3, 20, 1000}};
    gert::StorageShape shape = {{2, 3, 20}, {2, 3, 20}};
    gert::StorageShape yShape = {{120, 1000}, {120, 1000}};
    string td = ::DynPartUT::DynamicPartitionTilingRt20(xShape, shape, yShape);
    EXPECT_EQ(td, "50000 60 34359746368 4295213056 2 2 2 1000 1000 1000 1000 1 1000 0 0 0 0 0 0 ");
}
