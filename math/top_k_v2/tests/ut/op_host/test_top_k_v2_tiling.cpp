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
#include <vector>
#include <gtest/gtest.h>
#include "op_log.h"
#include "kernel_run_context_facker.h"
#include "experiment_ops.h"
#include "array_ops.h"
#include "op_tiling/op_tiling_util.h"
#include "op_tiling/runtime/top_k_v2_tiling.h"
#include "common/utils/ut_op_util.h"
#include "common_unittest.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "test_cube_util.h"
#include "top_k.h"

class AscendTopKV2Test : public testing::Test {
 protected:
  static void SetUpTestCase() {
    std::cout << "AscendTopKV2Test SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "AscendTopKV2Test TearDown" << std::endl;
  }
};

TEST_F(AscendTopKV2Test, test_tiling_small_merge_sort) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 32}, {1, 32}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(3)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();

}

TEST_F(AscendTopKV2Test, test_tiling_small_size_int32) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 3000}, {1, 3000}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(3)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_medium_size) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 4000000}, {1, 4000000}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(3)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}


TEST_F(AscendTopKV2Test, test_tiling_k_int32_indices_int64_small_merge_sort) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 32}, {1, 32}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(9)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();

}

TEST_F(AscendTopKV2Test, test_tiling_k_int64_indices_int64_small_size) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 3000}, {1, 3000}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(9)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, indieces_dtype_attr_unequal_indices_out) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 3147483647}, {1, 3147483647}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(3)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, last_axis_num_outof_range_int32max) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 3147483647}, {1, 3147483647}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 1}, {1, 1}};
gert::StorageShape y2 = {{1, 1}, {1, 1}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)},
      {"indices_dtype", ge::AnyValue::CreateFrom<int64_t>(9)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_4) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1, 8192}, {1, 8192}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1, 2}, {1, 2}};
gert::StorageShape y2 = {{1, 2}, {1, 2}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_5) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1024, 16384}, {1024, 16384}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1024, 16384}, {1024, 16384}};
gert::StorageShape y2 = {{1024, 16384}, {1024, 16384}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_6) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{1024, 640000}, {1024, 640000}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{1024, 2}, {1024, 2}};
gert::StorageShape y2 = {{1024, 2}, {1024, 2}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_7) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{63, 16384}, {63, 16384}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{63, 2}, {63, 2}};
gert::StorageShape y2 = {{63, 2}, {63, 2}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_8) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{100, 16384}, {100, 16384}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{100, 2}, {100, 2}};
gert::StorageShape y2 = {{100, 2}, {100, 2}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

TEST_F(AscendTopKV2Test, test_tiling_9) {
string compile_info_string = R"({
                                        "hardware_info": {
                                            "BT_SIZE": 0,
                                            "load3d_constraints": "1",
                                            "Intrinsic_fix_pipe_l0c2out": false,
                                            "Intrinsic_data_move_l12ub": true,
                                            "Intrinsic_data_move_l0c2ub": true,
                                            "Intrinsic_data_move_out2l1_nd2nz": false,
                                            "UB_SIZE": 196608,
                                            "L2_SIZE": 33554432,
                                            "L1_SIZE": 524288,
                                            "L0A_SIZE": 65536,
                                            "L0B_SIZE": 65536,
                                            "L0C_SIZE": 131072,
                                            "CORE_NUM": 64,
                                            "socVersion": "Ascend910_95"
                                        }
                                    })";
map<string, string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
map<string, string> soc_infos;
map<string, string> aicore_spec;
map<string, string> intrinsics;
GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

// platform info
fe::PlatFormInfos platform_info;
platform_info.Init();
// compile info
optiling::TopKCompileInfo compile_info;
compile_info.is_ascendc = true;
compile_info.core_num = 64;

std::string op_type("TopKV2");
ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
// tilingParseFunc simulate
auto kernel_holder = gert::KernelRunContextFaker()
                  .KernelIONum(2, 1)
                  .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                  .Outputs({&compile_info})
                  .Build();

ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
// tilingFunc simulate
auto param = gert::TilingData::CreateCap(4096);
ASSERT_NE(param, nullptr);
auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
gert::StorageShape x = {{100, 32}, {100, 32}};
gert::StorageShape k = {{1, 1}, {1, 1}};
gert::StorageShape y1 = {{100, 2}, {100, 2}};
gert::StorageShape y2 = {{100, 2}, {100, 2}};
auto holder = gert::TilingContextFaker()
    .NodeIoNum(2, 2)
    .IrInstanceNum({1, 1})
    .InputShapes({&x, &k})
    .OutputShapes({&y1, &y2})
    .CompileInfo(&compile_info)
    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
    .NodeAttrs({
      {"sorted", ge::AnyValue::CreateFrom<bool>(true)},
      {"dim", ge::AnyValue::CreateFrom<int64_t>(-1)},
      {"largest", ge::AnyValue::CreateFrom<bool>(true)}
      })
    .TilingData(param.get())
    .Workspace(ws_size)
    .Build();

gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

// workspaces nullptr return failed
tiling_func(tiling_context);
// todo check tiling result
auto tiling_key = tiling_context->GetTilingKey();
}

