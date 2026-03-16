/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_right_shift_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../../../op_host/arch35/right_shift_tiling_arch35.h"

using namespace std;

class RightShiftTiling : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "RightShiftTiling Ascend C SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "RightShiftTiling Ascend C TearDown" << std::endl;
  }
};

static string TilingData2Str(const gert::TilingData *tiling_data) {
  auto data = tiling_data->GetData();
  string result;
  for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
    result += std::to_string((reinterpret_cast<const int64_t *>(tiling_data->GetData())[i / sizeof(int64_t)]));
    result += " ";
  }

  return result;
}

static void ExecuteTestCase(ge::DataType x1Dtype, ge::DataType x2Dtype, ge::DataType yDtype, 
                            gert::StorageShape x1Shape, gert::StorageShape x2Shape, gert::StorageShape yShape,
                            int tilingKeyValue, string expectTilingData, ge::graphStatus status = ge::GRAPH_SUCCESS) {
  string compile_info_string = R"({
      "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false, 
                        "Intrinsic_data_move_l12ub": true, 
                        "Intrinsic_data_move_l0c2ub": true, 
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64, "socVersion": "Ascend910_95"}
                        })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  map<string, string> socversions = {{"Short_SoC_version", "Ascend910_95"}};
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, socversions);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();
    
  // compile info
  optiling::BroadcastCompileInfo compile_info;

  std::string op_type("RightShift");
  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
  auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

  // tilingParseFunc simulate
  auto kernel_holder = gert::KernelRunContextFaker()
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char *>("{}"), reinterpret_cast<void *>(&platform_info)})
                      .Outputs({&compile_info})
                      .Build();

  ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socversions);

  ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  ASSERT_NE(param, nullptr);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get()); 
  auto holder = gert::TilingContextFaker()
                    .NodeIoNum(2, 1)
                    .IrInstanceNum({1, 1})
                    .InputShapes({&x1Shape, &x2Shape})
                    .OutputShapes({&yShape})
                    .CompileInfo(&compile_info)
                    .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                    .NodeInputTd(0, x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, x2Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .TilingData(param.get())
                    .Workspace(ws_size)
                    .Build();
                    
  gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
  ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
  tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);

  // workspaces nullptr return failed
  EXPECT_EQ(tiling_func(tiling_context), status);
  if (status == ge::GRAPH_FAILED) {
    return;
  }
  auto tiling_key = tiling_context->GetTilingKey();
  EXPECT_EQ(tiling_key, tilingKeyValue);
  auto tiling_data_result = TilingData2Str(tiling_context->GetRawTilingData());
  EXPECT_EQ(tiling_data_result, expectTilingData);
}

TEST_F(RightShiftTiling, test_tiling_int8_001) {
  ge::DataType x1Dtype = ge::DT_INT8;
  ge::DataType x2Dtype = ge::DT_INT8;
  ge::DataType yDtype = ge::DT_INT8;
  gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
  gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
  gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
  int tilingKeyValue = 65544;
  string expectTilingData = "8192 34359738880 ";
  ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
    tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}

TEST_F(RightShiftTiling, test_tiling_int8_f_002) {
    ge::DataType x1Dtype = ge::DT_FLOAT16;
    ge::DataType x2Dtype = ge::DT_INT8;
    ge::DataType yDtype = ge::DT_INT8;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 65536;
    string expectTilingData = "4294967296 34084860461056 256 2 1 1 2 7936 2 8192 0 0 0 0 0 0 0 1 "
                              "0 0 0 0 0 0 0 0 0 0 0 8192 0 0 0 0 0 0 0 8192 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 4453159313439771853 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
      tilingKeyValue, expectTilingData, ge::GRAPH_FAILED);
}

TEST_F(RightShiftTiling, test_tiling_int16_001) {
    ge::DataType x1Dtype = ge::DT_INT16;
    ge::DataType x2Dtype = ge::DT_INT16;
    ge::DataType yDtype = ge::DT_INT16;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 196616;
    string expectTilingData = "8192 68719476992 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
        tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}

TEST_F(RightShiftTiling, test_tiling_uint16_002) {
    ge::DataType x1Dtype = ge::DT_UINT16;
    ge::DataType x2Dtype = ge::DT_UINT16;
    ge::DataType yDtype = ge::DT_UINT16;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 262152;
    string expectTilingData = "8192 68719476992 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
        tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}

TEST_F(RightShiftTiling, test_tiling_int32_001) {
    ge::DataType x1Dtype = ge::DT_INT32;
    ge::DataType x2Dtype = ge::DT_INT32;
    ge::DataType yDtype = ge::DT_INT32;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 327688;
    string expectTilingData = "8192 137438953600 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
        tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}

TEST_F(RightShiftTiling, test_tiling_uint32_002) {
    ge::DataType x1Dtype = ge::DT_UINT32;
    ge::DataType x2Dtype = ge::DT_UINT32;
    ge::DataType yDtype = ge::DT_UINT32;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 393224;
    string expectTilingData = "8192 137438953600 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
        tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}

TEST_F(RightShiftTiling, test_tiling_int64_001) {
    ge::DataType x1Dtype = ge::DT_INT64;
    ge::DataType x2Dtype = ge::DT_INT64;
    ge::DataType yDtype = ge::DT_INT64;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 458760;
    string expectTilingData = "8192 137438953600 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
        tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}

TEST_F(RightShiftTiling, test_tiling_uint64_002) {
    ge::DataType x1Dtype = ge::DT_UINT64;
    ge::DataType x2Dtype = ge::DT_UINT64;
    ge::DataType yDtype = ge::DT_UINT64;
    gert::StorageShape x1Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape x2Shape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    gert::StorageShape yShape = {{1, 64, 2, 64}, {1, 64, 2, 64}}; 
    int tilingKeyValue = 524296;
    string expectTilingData = "8192 137438953600 ";
    ExecuteTestCase(x1Dtype, x2Dtype, yDtype, x1Shape, x2Shape, yShape, 
        tilingKeyValue, expectTilingData, ge::GRAPH_SUCCESS);
}