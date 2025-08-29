/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <nlohmann/json.hpp>
#include <gtest/gtest.h>
#include "../../../op_host/is_finite_tiling.h"
#include "platform/platform_infos_def.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "tiling_context_faker.h"

using namespace std;

class IsFiniteTiling : public testing::Test {
protected:
    static void SetUpTestCase() {
        cout << "IsFiniteTiling SetUp" << endl;
    }

    static void TearDownTestCase() {
        cout << "IsFiniteTiling TearDown " << endl;
    }
};

template <typename T>
static string to_string(void* buf, size_t size) {
    string result;
    const T* data = reinterpret_cast<const T*>(buf);
    size_t len = size / sizeof(T);
    for (size_t i = 0; i < len; i++) {
        result += std::to_string(data[i]);
        result += " ";
    }
    return result;
}

static void GetPlatFormInfos(const char* compileInfoStr, map<string, string>& socInfos, map<string, string>& aicoreSpec,
                             map<string, string>& intrinsics) {
    string default_hardward_info = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
                          "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
                          "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 262144, "L2_SIZE": 33554432,
                          "L1_SIZE": 1048576, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
                          "CORE_NUM": 32}})";
    nlohmann::json compileInfoJson = nlohmann::json::parse(compileInfoStr);
    if (compileInfoJson.type() != nlohmann::json::value_t::object) {
        compileInfoJson = nlohmann::json::parse(default_hardward_info.c_str());
    }

    map<string, string> socInfoKeys = {{"ai_core_cnt", "CORE_NUM"},
                                       {"l2_size", "L2_SIZE"},
                                       {"cube_core_cnt", "cube_core_cnt"},
                                       {"vector_core_cnt", "vector_core_cnt"},
                                       {"core_type_list", "core_type_list"}};
    socInfos["core_type_list"] = "AICore";

    for (auto &t : socInfoKeys) {
        if (compileInfoJson.contains("hardware_info") && compileInfoJson["hardware_info"].contains(t.second)) {
            auto &objJson = compileInfoJson["hardware_info"][t.second];
            if (objJson.is_number_integer()) {
                socInfos[t.first] = to_string(compileInfoJson["hardware_info"][t.second].get<uint32_t>());
            } else if (objJson.is_string()) {
                socInfos[t.first] = objJson;
            }
        }
    }
    map<string, string> aicoreSpecKeys = {{"ub_size", "UB_SIZE"},
                                          {"l0_a_size", "L0A_SIZE"},
                                          {"l0_b_size", "L0B_SIZE"},
                                          {"l0_c_size", "L0C_SIZE"},
                                          {"l1_size", "L1_SIZE"},
                                          {"bt_size", "BT_SIZE"},
                                          {"load3d_constraints", "load3d_constraints"}};
    aicoreSpec["cube_freq"] = "cube_freq";
    for (auto &t : aicoreSpecKeys) {
        if (compileInfoJson.contains("hardware_info") && compileInfoJson["hardware_info"].contains(t.second)) {
            if (t.second == "load3d_constraints") {
                aicoreSpec[t.first] = compileInfoJson["hardware_info"][t.second].get<string>();
            } else {
                aicoreSpec[t.first] = to_string(compileInfoJson["hardware_info"][t.second].get<uint32_t>());
            }
        }
    }

    std::string intrinsicsKeys[] = {"Intrinsic_data_move_l12ub", "Intrinsic_data_move_l0c2ub",
                                    "Intrinsic_fix_pipe_l0c2out", "Intrinsic_data_move_out2l1_nd2nz",
                                    "Intrinsic_matmul_ub_to_ub", "Intrinsic_conv_ub_to_ub",
                                    "Intrinsic_data_move_l12bt"};
    for (string key : intrinsicsKeys) {
        if (compileInfoJson.contains("hardware_info") && compileInfoJson["hardware_info"].contains(key) &&
            compileInfoJson["hardware_info"][key].get<bool>()) {
            intrinsics[key] = "float16";
            if (key.find("Intrinsic_data_move_l12bt") != string::npos) {
                intrinsics[key] = "bf16";
            }
        }
    }
}

static void ExecuteTestCase(ge::DataType inputDtype, ge::DataType outputDtype, gert::StorageShape inputShape,
                            gert::StorageShape outputShape, uint64_t expectTilingKey, string expectTilingData,
                            ge::graphStatus expectResult = ge::GRAPH_SUCCESS) {
    /* 1. construct input/output tensors */
    gert::StorageShape xStorageShape = inputShape;
    gert::StorageShape yStorageShape = outputShape;
    std::vector<gert::Tensor *> inputTensors = {(gert::Tensor *)&xStorageShape};
    std::vector<gert::Tensor *> outputTensors = {(gert::Tensor *)&yStorageShape};

    // 2. construct compile info
    optiling::IsFiniteCompileInfo compileInfo;
    compileInfo.totalCoreNum = 64;
    compileInfo.ubSize = 262144;
    compileInfo.isRegbase = true;

    // 3. construct platform info
    fe::PlatFormInfos platformInfo;
    platformInfo.Init();

    // 4. construct tilingdata
    auto tilingData = gert::TilingData::CreateCap(4096);
    ASSERT_NE(tilingData, nullptr);

    // 5. construct workspace
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(4096);
    auto workspace = reinterpret_cast<gert::ContinuousVector *>(workspaceHolder.get());

    // 6. construct tiling context
    auto contextHolder = gert::TilingContextFaker()
        .SetOpType("IsFinite")
        .NodeIoNum(1, 1)
        .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .InputTensors(inputTensors)
        .OutputTensors(outputTensors)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .TilingData(tilingData.get())
        .Workspace(workspace)
        .Build();

    // 7. set platform info to tiling context
    string compileInfoString = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 64, "socVersion": "Ascend910_95"}
                          })";
    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socversions = {{"Short_SoC_version", "Ascend910_95"}};
    GetPlatFormInfos(compileInfoString.c_str(), socInfos, aicoreSpec, intrinsics);
    auto tilingContext = contextHolder.GetContext();
    ASSERT_NE(tilingContext->GetPlatformInfo(), nullptr);
    tilingContext->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    tilingContext->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tilingContext->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    tilingContext->GetPlatformInfo()->SetPlatformRes("version", socversions);

    // 8. get tiling func
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto tilingFunc = spaceRegistry->GetOpImpl("IsFinite")->tiling;

    // 9. check tiling func
    EXPECT_EQ(tilingFunc(tilingContext), expectResult);
    if (expectResult == ge::GRAPH_FAILED) {
        return;
    }

    // 10. check tiling key
    auto tilingKeyResult = tilingContext->GetTilingKey();
    ASSERT_EQ(tilingKeyResult, expectTilingKey);

    // 11. check tiling data
    auto rawTilingData = tilingContext->GetRawTilingData();
    auto tilingDataResult = to_string<int64_t>(rawTilingData->GetData(), rawTilingData->GetDataSize());
    EXPECT_EQ(tilingDataResult, expectTilingData);
}

TEST_F(IsFiniteTiling, ascend910D1_test_tiling_fp16_001) {
    gert::StorageShape inputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    gert::StorageShape outputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
    uint64_t expectTilingKey = 6;
    string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 0 0 ";
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_BOOL, inputShape, outputShape, expectTilingKey, expectTilingData);
}

TEST_F(IsFiniteTiling, is_finite_test_tiling_float16_1) {
    gert::StorageShape inputShape = {{3, 6, 5}, {3, 6, 5}};
    gert::StorageShape outputShape = {{3, 6, 5}, {3, 6, 5}};
    uint64_t expectTilingKey = 6;
    string expectTilingData = "1 90 96 1 5376 1 1 96 90 5376 0 0 ";
    ExecuteTestCase(ge::DT_FLOAT16, ge::DT_BOOL, inputShape, outputShape, expectTilingKey, expectTilingData);
}

//TEST_F(IsFiniteTiling, is_finite_test_tiling_float16_1) {
//    std::string op_type("IsFinite");
//    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
//
//     printf("==== debug ut: execute case: is_finite_test_tiling_float16_1 ====");
//    string compile_info_string = R"({
//                                        "hardware_info": {
//                                            "BT_SIZE": 0,
//                                            "load3d_constraints": "1",
//                                            "Intrinsic_fix_pipe_l0c2out": false,
//                                            "Intrinsic_data_move_l12ub": true,
//                                            "Intrinsic_data_move_l0c2ub": true,
//                                            "Intrinsic_data_move_out2l1_nd2nz": false,
//                                            "UB_SIZE": 196608,
//                                            "L2_SIZE": 33554432,
//                                            "L1_SIZE": 524288,
//                                            "L0A_SIZE": 65536,
//                                            "L0B_SIZE": 65536,
//                                            "L0C_SIZE": 131072,
//                                            "CORE_NUM": 48
//                                        }
//                                    })";
//    map<string, string> soc_infos;
//    map<string, string> aicore_spec;
//    map<string, string> intrinsics;
//    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
//
//    // platform info
//    fe::PlatFormInfos platform_info;
//    platform_info.Init();
//    // compile info
//    optiling::IsFiniteCompileInfo compile_info;
//
//    // tilingParseFunc simulate
//    auto kernel_holder =
//        gert::KernelRunContextFaker()
//            .KernelIONum(2, 1)
//            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
//            .Outputs({&compile_info})
//            .Build();
//
//    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
//                                                                                            intrinsics);
//
//    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
//
//    // tilingFunc simulate
//    auto param = gert::TilingData::CreateCap(4096);
//    ASSERT_NE(param, nullptr);
//    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//    gert::StorageShape inputs = {{3, 6, 5}, {3, 6, 5}};
//    gert::StorageShape ouputs = {{3, 6, 5}, {3, 6, 5}};
//    auto holder = gert::TilingContextFaker()
//                      .NodeIoNum(1, 1)
//                      .IrInstanceNum({1})
//                      .InputShapes({&inputs})
//                      .OutputShapes({&ouputs})
//                      .CompileInfo(&compile_info)
//                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
//                      .NodeOutputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
//                      .TilingData(param.get())
//                      .Workspace(ws_size)
//                      .Build();
//
//    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
//
//    // workspaces nullptr return failed
//    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//    // todo check tiling result
//    auto tiling_key = tiling_context->GetTilingKey();
//    ASSERT_EQ(tiling_key, 1);
//}
//
//TEST_F(IsFiniteTiling, is_finite_test_tiling_float32_2) {
//    std::string op_type("IsFinite");
//    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
//
//    string compile_info_string = R"({
//                                        "hardware_info": {
//                                            "BT_SIZE": 0,
//                                            "load3d_constraints": "1",
//                                            "Intrinsic_fix_pipe_l0c2out": false,
//                                            "Intrinsic_data_move_l12ub": true,
//                                            "Intrinsic_data_move_l0c2ub": true,
//                                            "Intrinsic_data_move_out2l1_nd2nz": false,
//                                            "UB_SIZE": 196608,
//                                            "L2_SIZE": 33554432,
//                                            "L1_SIZE": 524288,
//                                            "L0A_SIZE": 65536,
//                                            "L0B_SIZE": 65536,
//                                            "L0C_SIZE": 131072,
//                                            "CORE_NUM": 48
//                                        }
//                                    })";
//    map<string, string> soc_infos;
//    map<string, string> aicore_spec;
//    map<string, string> intrinsics;
//    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
//
//    // platform info
//    fe::PlatFormInfos platform_info;
//    platform_info.Init();
//    // compile info
//    optiling::IsFiniteCompileInfo compile_info;
//
//    // tilingParseFunc simulate
//    auto kernel_holder =
//        gert::KernelRunContextFaker()
//            .KernelIONum(2, 1)
//            .Inputs({const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform_info)})
//            .Outputs({&compile_info})
//            .Build();
//
//    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
//                                                                                            intrinsics);
//
//    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
//
//    // tilingFunc simulate
//    auto param = gert::TilingData::CreateCap(4096);
//    ASSERT_NE(param, nullptr);
//    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
//    gert::StorageShape inputs = {{3, 6, 5}, {3, 6, 5}};
//    gert::StorageShape ouputs = {{3, 6, 5}, {3, 6, 5}};
//    auto holder = gert::TilingContextFaker()
//                      .NodeIoNum(1, 1)
//                      .IrInstanceNum({1})
//                      .InputShapes({&inputs})
//                      .OutputShapes({&ouputs})
//                      .CompileInfo(&compile_info)
//                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
//                      .NodeOutputTd(0, ge::DT_BOOL, ge::FORMAT_ND, ge::FORMAT_ND)
//                      .TilingData(param.get())
//                      .Workspace(ws_size)
//                      .Build();
//
//    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//    holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
//
//    // workspaces nullptr return failed
//    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
//    // todo check tiling result
//    auto tiling_key = tiling_context->GetTilingKey();
//    ASSERT_EQ(tiling_key, 2);
//}
//
//static void ExecuteTestCase(
//  ge::DataType inputDtype,
//  ge::DataType outputDtype,
//  gert::StorageShape shape1,
//  gert::StorageShape shape2,
//  uint64_t tilingKeyValue,
//  string expectTilingData,
//  ge::graphStatus status = ge::GRAPH_SUCCESS) {
//  string compile_info_string = R"({
//        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
//                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true,
//                          "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
//                          "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
//                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
//                          "CORE_NUM": 64, "socVersion": "Ascend910_95"}
//                          })";
//  map<string, string> soc_infos;
//  map<string, string> aicore_spec;
//  map<string, string> intrinsics;
//  map<string, string> socversions = {{"Short_SoC_version", "Ascend910_95"}};
//  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
//
//  // platform info
//  fe::PlatFormInfos platform_info;
//  platform_info.Init();
//
//  // compile info
//  optiling::IsFiniteCompileInfo compile_info;
//
//  compile_info.totalCoreNum = 64;
//  compile_info.ubSize = 262144;
//  compile_info.isRegbase = true;
//
//  std::string op_type("IsFinite");
//  ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
//  auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
//  // tilingFunc simulate
//  auto param = gert::TilingData::CreateCap(4096);
//  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
//  auto ws_size = reinterpret_cast<gert::ContinuousVector *>(workspace_size_holer.get());
//  ASSERT_NE(param, nullptr);
//  auto holder = gert::TilingContextFaker()
//                    .NodeIoNum(1, 1)
//                    .IrInstanceNum({1})
//                    .InputShapes({&shape1})
//                    .OutputShapes({&shape2})
//                    .CompileInfo(&compile_info)
//                    .PlatformInfo(reinterpret_cast<char*>(&platform_info))
//                    .NodeInputTd(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
//                    .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
//                    .TilingData(param.get())
//                    .Workspace(ws_size)
//                    .Build();
//
//  gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
//  ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
//  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
//  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
//  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
//  holder.GetContext<gert::TilingContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
//  tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);
//
//  // workspaces nullptr return failed
//  EXPECT_EQ(tiling_func(tiling_context), status);
//  if (status == ge::GRAPH_FAILED) {
//    return;
//  }
//  // todo check tiling result
//  auto tiling_key = tiling_context->GetTilingKey();
//  auto block_dim = tiling_context->GetBlockDim();
//  auto raw_tiling_data = tiling_context->GetRawTilingData();
//  auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
//  ASSERT_EQ(tiling_key, tilingKeyValue);
//  EXPECT_EQ(tiling_data_result, expectTilingData);
//}

//TEST_F(IsFiniteTiling, ascend910D1_test_tiling_bf16_002) {
//  gert::StorageShape inputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//  string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 ";
//  uint64_t tilingKey = 10;
//  ExecuteTestCase(ge::DT_BF16, ge::DT_BOOL, inputShape, inputShape, tilingKey, expectTilingData, ge::GRAPH_SUCCESS);
//}
//
//TEST_F(IsFiniteTiling, ascend910D1_test_tiling_fp32_003) {
//  gert::StorageShape inputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//  string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 ";
//  uint64_t tilingKey = 14;
//  ExecuteTestCase(ge::DT_FLOAT, ge::DT_BOOL, inputShape, inputShape, tilingKey, expectTilingData, ge::GRAPH_SUCCESS);
//}
//
//TEST_F(IsFiniteTiling, ascend910D1_test_tiling_failed_empty_tensor_004) {
//  gert::StorageShape inputShape = {{1, 0, 2, 64}, {1, 0, 2, 64}};
//  string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 ";
//  uint64_t tilingKey = 14;
//  ExecuteTestCase(ge::DT_FLOAT, ge::DT_BOOL, inputShape, inputShape, tilingKey, expectTilingData, ge::GRAPH_FAILED);
//}
//
//TEST_F(IsFiniteTiling, ascend910D1_test_tiling_failed_unsupported_input_type_005) {
//  gert::StorageShape inputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//  string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 ";
//  uint64_t tilingKey = 14;
//  ExecuteTestCase(ge::DT_DOUBLE, ge::DT_BOOL, inputShape, inputShape, tilingKey, expectTilingData, ge::GRAPH_FAILED);
//}
//
//TEST_F(IsFiniteTiling, ascend910D1_test_tiling_failed_unsupported_output_type_006) {
//  gert::StorageShape inputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//  string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 ";
//  uint64_t tilingKey = 14;
//  ExecuteTestCase(ge::DT_FLOAT, ge::DT_FLOAT, inputShape, inputShape, tilingKey, expectTilingData, ge::GRAPH_FAILED);
//}
//
//TEST_F(IsFiniteTiling, ascend910D1_test_tiling_failed_shape_input_output_diff_007) {
//  gert::StorageShape inputShape = {{1, 64, 2, 64}, {1, 64, 2, 64}};
//  gert::StorageShape outputShape = {{1, 64, 3, 64}, {1, 64, 3, 64}};
//  string expectTilingData = "1 8192 4096 2 5376 1 1 4096 4096 5376 ";
//  uint64_t tilingKey = 14;
//  ExecuteTestCase(ge::DT_FLOAT, ge::DT_BOOL, inputShape, outputShape, tilingKey, expectTilingData, ge::GRAPH_FAILED);
//}
