/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>

#include <gtest/gtest.h>
#include "register/op_tiling_registry.h"
#include "common_unittest.h"
#include "array_ops.h"
#include "test_common.h"
#include "op_tiling/op_tiling_util.h"
#include "common/utils/ut_op_util.h"
#include "array_ops.h"
#include "view_copy.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;
using namespace ut_util;
using namespace ge;

class ViewCopyTilingTest : public testing::Test {
protected:
  static void SetUpTestCase() {
    std::cout << "ViewCopyTilingTest SetUp" << std::endl;
  }

  static void TearDownTestCase() {
    std::cout << "ViewCopyTilingTest TearDown" << std::endl;
  }
};

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> &const_tensors) {
  std::unique_ptr<uint8_t[]> input_tensor_holder =
    std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
  auto input_tensor = reinterpret_cast<gert::Tensor *>(input_tensor_holder.get());
  gert::Tensor tensor({{data_size}, {data_size}},               // shape
                      {ge::FORMAT_ND, ge::FORMAT_ND, {}},        // format
                      gert::kFollowing,                          // placement
                      dtype,                                     //dt
                      nullptr);
  std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
  auto tensor_data = reinterpret_cast<T *>(input_tensor + 1);
  for(int64_t i =0; i < data_size; i++) {
    tensor_data[i] = const_data[i];
  }
  input_tensor->SetData(gert::TensorData{tensor_data});
  auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
  const_tensors.push_back(std::move(pair));
}

static string to_string(const std::stringstream& tiling_data) {
  auto data = tiling_data.str();
  string result;
  int64_t tmp = 0;
  
  for (size_t i = 0; i < data.length(); i += sizeof(int64_t)) {
    memcpy(&tmp, data.c_str() + i, sizeof(tmp));
    result += std::to_string(tmp);
    result += " ";
  }

  return result;
}

static void ExecuteTestCase(ge::DataType dtype, gert::StorageShape dst_shape, int64_t size_stride_dim,
                            gert::StorageShape src_shape, int32_t* dst_src_size, int32_t* dst_strides,
                            int32_t* src_strides, string expect) {
  gert::StorageShape dst_size_shape = {{size_stride_dim}, {size_stride_dim}};
  gert::StorageShape dst_strides_shape = {{size_stride_dim}, {size_stride_dim}};
  gert::StorageShape dst_offset_shape = {{1}, {1}};
  gert::StorageShape src_size_shape = {{size_stride_dim}, {size_stride_dim}};
  gert::StorageShape src_strides_shape = {{size_stride_dim}, {size_stride_dim}};
  gert::StorageShape src_offset_shape = {{1}, {1}};

  int32_t dst_offset[1] = {0};
  int32_t src_offset[1] = {0};
  std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
  SetConstInput(1, ge::DT_INT32, dst_src_size, size_stride_dim, const_tensors);
  SetConstInput(2, ge::DT_INT32, dst_strides, size_stride_dim, const_tensors);
  SetConstInput(3, ge::DT_INT32, dst_offset, 1, const_tensors);
  SetConstInput(5, ge::DT_INT32, dst_src_size, size_stride_dim, const_tensors);
  SetConstInput(6, ge::DT_INT32, src_strides, size_stride_dim, const_tensors);
  SetConstInput(7, ge::DT_INT32, src_offset, 1, const_tensors);

  string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();

  // compile info
  optiling::ViewCopyCompileInfo compile_info;

  std::string op_type("ViewCopy");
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
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
  ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector *>(workspace_size_holer.get());
  ASSERT_NE(param, nullptr);
  auto holder = gert::TilingContextFaker()
                    .NodeIoNum(8, 1)
                    .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                    .InputShapes({&dst_shape,
                                  &dst_size_shape,
                                  &dst_strides_shape,
                                  &dst_offset_shape,
                                  &src_shape,
                                  &src_size_shape,
                                  &src_strides_shape,
                                  &src_offset_shape})
                    .OutputShapes({&dst_shape})
                    .CompileInfo(&compile_info)
                    .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                    .NodeInputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(4, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(7, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeAttrs({})
                    .ConstInput(const_tensors)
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
  EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

  // todo check tiling result
  auto tiling_key = tiling_context->GetTilingKey();
  auto block_dim = tiling_context->GetBlockDim();
  auto raw_tiling_data = tiling_context->GetRawTilingData();
  auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
  std::cout<<tiling_data_result<<std::endl;
  EXPECT_EQ(tiling_data_result, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_1) {
  // case: Trans.
  // dst = [16, 25, 20, 20], dst_size = [16, 400, 2], dst_strides = [10000, 1, 400], dst_offset = 0
  // src = [16, 400, 2], src_size = [16, 400, 2], src_strides = [800, 2, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{16, 25, 20, 20};
  std::vector<int64_t> input4{16, 400, 2};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{16, 25, 20, 20};

  std::vector<int32_t> dst_size_vec{16, 400, 2};
  std::vector<int32_t> dst_stride_vec{10000, 1, 400};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "6 2 400 0 800 16 0 0 800 10000 0 0 0 0 100 0 0 0 0 0 0 0 0 0 0 0 0 \
0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_2) {
  // case: SingleDataMove
  // dst = [100, 10], dst_size = [100, 8], dst_strides = [10, 1], dst_offset = 0
  // src = [100, 8], src_size = [100, 8], src_strides = [8, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{100, 10};
  std::vector<int64_t> input4{100, 8};
  std::vector<int64_t> input5{2};
  std::vector<int64_t> input6{2};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{100, 10};

  std::vector<int32_t> dst_size_vec{100, 8};
  std::vector<int32_t> dst_stride_vec{10, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{2};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "4 8 10 0 1 100 1 65432 8 10 0 8 8179 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 \
0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_3) {
  // case: SingleDataMove
  // dst = [1, 4, 50, 128, 128], dst_size = [1, 4, 128, 128], dst_strides = [3276800, 819200, 128, 1], dst_offset = 0
  // src = [1, 4, 128, 128], src_size = [1, 4, 128, 128], src_strides = [65536, 16384, 128, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{1, 4, 50, 128, 128};
  std::vector<int64_t> input4{1, 4, 128, 128};
  std::vector<int64_t> input5{4};
  std::vector<int64_t> input6{4};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{1, 4, 50, 128, 128};

  std::vector<int32_t> dst_size_vec{1, 4, 128, 128};
  std::vector<int32_t> dst_stride_vec{3276800, 819200, 128, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{4};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "4 16384 819200 0 1 4 1 65432 16384 819200 0 16384 8179 2048 0 0 0 \
0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_4) {
  // case: SingleDataMove
  // dst = [100, 72000], dst_size = [100, 70000], dst_strides = [72000, 1], dst_offset = 0
  // src = [100, 70000], src_size = [100, 70000], src_strides = [70000, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{100, 72000};
  std::vector<int64_t> input4{100, 70000};
  std::vector<int64_t> input5{2};
  std::vector<int64_t> input6{2};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{100, 72000};

  std::vector<int32_t> dst_size_vec{100, 70000};
  std::vector<int32_t> dst_stride_vec{72000, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{2};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "4 70000 72000 0 1 100 2 65432 70000 72000 0 4568 8179 571 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_5) {
  // case: BatchSetAs
  // dst = [16, 6069, 25], dst_size = [16, 6069, 20], dst_strides = [151725, 25, 1], dst_offset = 0
  // src = [16, 6069, 20], src_size = [16, 6069, 20], src_strides = [121380, 20, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{16, 6069, 25};
  std::vector<int64_t> input4{16, 6069, 20};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{16, 6069, 25};

  std::vector<int32_t> dst_size_vec{16, 6069, 20};
  std::vector<int32_t> dst_stride_vec{151725, 25, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "1 20 25 0 1448 68 0 0 28960 36200 88 0 3620 220 4525 275 0 0 0 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_6) {
  // case: BatchDataMove
  // dst = [16, 8, 193, 192], dst_size = [16, 8, 192, 192], dst_strides = [296448, 37056, 192, 1], dst_offset = 0
  // src = [16, 8, 192, 192], src_size = [16, 8, 192, 192], src_strides = [294912, 36864, 192, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{16, 8, 193, 192};
  std::vector<int64_t> input4{16, 8, 192, 192};
  std::vector<int64_t> input5{4};
  std::vector<int64_t> input6{4};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{16, 8, 193, 192};

  std::vector<int32_t> dst_size_vec{16, 8, 192, 192};
  std::vector<int32_t> dst_stride_vec{296448, 37056, 192, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{4};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "2 36864 37056 0 1 128 150958080 0 36864 37056 0 0 4608 0 0 0 4608 24 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_7) {
  // case: BatchDataMove
  // dst = [8, 8400, 4], dst_size = [8, 8400, 2], dst_strides = [33600, 4, 1], dst_offset = 0
  // src = [8, 8400, 2], src_size = [8, 8400, 2], src_strides = [16800, 2, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{8, 8400, 4};
  std::vector<int64_t> input4{8, 8400, 2};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{8, 8400, 4};

  std::vector<int32_t> dst_size_vec{8, 8400, 2};
  std::vector<int32_t> dst_stride_vec{33600, 4, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "1 2 4 0 2104 32 0 0 4208 8416 1976 0 526 494 1052 988 0 0 0 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_8) {
  // case: Mix
  // dst = [100, 40], dst_size = [100, 35], dst_strides = [40, 1], dst_offset = 0
  // src = [100, 35], src_size = [100, 35], src_strides = [35, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{100, 40};
  std::vector<int64_t> input4{100, 35};
  std::vector<int64_t> input5{2};
  std::vector<int64_t> input6{2};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{100, 40};

  std::vector<int32_t> dst_size_vec{100, 35};
  std::vector<int32_t> dst_stride_vec{40, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{2};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "3 35 40 0 1 100 1 65432 35 8 0 35 8179 5 140 0 4 0 3 0 0 0 0 0 0 0 1635 1 \
20 100 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_9) {
  // case: SingleSetAs
  // dst = [100, 60000], dst_size = [100, 5], dst_strides = [60000, 1], dst_offset = 0
  // src = [100, 5], src_size = [100, 5], src_strides = [5, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{100, 60000};
  std::vector<int64_t> input4{100, 5};
  std::vector<int64_t> input5{2};
  std::vector<int64_t> input6{2};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{100, 60000};

  std::vector<int32_t> dst_size_vec{100, 5};
  std::vector<int32_t> dst_stride_vec{60000, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{2};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "5 5 60000 0 1 100 0 0 8 8 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 \
0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_10) {
  // case: Conv
  // dst = [8192, 2, 1708, 2], dst_size = [8192, 2, 1708], dst_strides = [6832, 3416, 2], dst_offset = 0
  // src = [8192, 2, 1708], src_size = [8192, 2, 1708], src_strides = [3416, 1708, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{8192, 2, 1708, 2};
  std::vector<int64_t> input4{8192, 2, 1708};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{8192, 2, 1708, 2};

  std::vector<int32_t> dst_size_vec{8192, 2, 1708};
  std::vector<int32_t> dst_stride_vec{6832, 3416, 2};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "1 1 2 0 43616 642 0 0 43616 87232 26016 0 2726 1626 5452 3252 0 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_11) {
  // case: Conv
  // dst = [8192, 1, 13664, 2], dst_size = [8192, 1, 13664], dst_strides = [27328, 27328, 2], dst_offset = 0
  // src = [8192, 1, 13664], src_size = [8192, 1, 13664], src_strides = [13664, 13664, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{8192, 1, 13664, 2};
  std::vector<int64_t> input4{8192, 1, 13664};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{8192, 1, 13664, 2};

  std::vector<int32_t> dst_size_vec{8192, 1, 13664};
  std::vector<int32_t> dst_stride_vec{27328, 27328, 2};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "1 1 2 0 43616 2567 0 0 43616 87232 16832 0 2726 1052 5452 2104 0 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_BF16) {
  // case: Conv
  // dst = [8192, 1, 13664, 2], dst_size = [8192, 1, 13664], dst_strides = [27328, 27328, 2], dst_offset = 0
  // src = [8192, 1, 13664], src_size = [8192, 1, 13664], src_strides = [13664, 13664, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{8192, 1, 13664, 2};
  std::vector<int64_t> input4{8192, 1, 13664};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{8192, 1, 13664, 2};

  std::vector<int32_t> dst_size_vec{8192, 1, 13664};
  std::vector<int32_t> dst_stride_vec{27328, 27328, 2};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_BF16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_BF16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_BF16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "1 1 2 0 43616 2567 0 0 43616 87232 16832 0 2726 1052 5452 2104 0 0 0 0 0 \
0 0 0 0 0 0 0 0 0 0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_PartialTrans) {
  // case: PartialTrans
  // dst = [64, 64, 1001, 1], dst_size = [1, 58, 64], dst_strides = [1, 1, 1001], dst_offset = 633
  // src = [1, 58, 64], src_size = [1, 58, 64], src_strides = [3712, 64, 1], src_offset = 0
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{64, 64, 1001, 1};
  std::vector<int64_t> input4{1, 58, 64};
  std::vector<int64_t> input5{1, 58, 64};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{64, 64, 1001, 1};

  std::vector<int32_t> dst_size_vec{1, 58, 64};
  std::vector<int32_t> dst_stride_vec{1, 1, 1001};
  std::vector<int32_t> dst_offset_vec{633};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "8 58 1001 633 0 64 0 0 3712 64 0 0 232 0 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 \
0 0 0 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_Four_To_Three_Dim) {
  // case: Three_Dim
  //  dst_size = [16, 256, 1, 257], dst_strides = [262656, 513, 262656, 1]
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{16, 2, 256, 513};
  std::vector<int64_t> input4{16, 256, 1, 257};
  std::vector<int64_t> input5{4};
  std::vector<int64_t> input6{4};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{16, 2, 256, 513};

  std::vector<int32_t> dst_size_vec{16, 256, 1, 257};
  std::vector<int32_t> dst_stride_vec{262656, 513, 262656, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{4};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "10 0 0 0 0 16 0 65536 65792 262656 256 1 16 0 0 261744 256 0 241 256 16 2 2 0 1 \
0 0 0 16 15 31 257 513 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_Three_Dim) {
  // case: Three_Dim
  //  dst_size = [16, 256, 257], dst_strides = [262656, 513, 1]
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{16, 2*256, 513};
  std::vector<int64_t> input4{16, 256 ,257};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{16, 2*256, 513};

  std::vector<int32_t> dst_size_vec{16, 256, 257};
  std::vector<int32_t> dst_stride_vec{262656, 513, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "10 0 0 0 0 16 0 65536 65792 262656 256 1 16 0 0 261744 256 0 241 256 16 2 2 0 1 \
0 0 0 16 15 31 257 513 32 1 0 0 1 0 0 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_Four_Dim) {
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{192, 2, 256, 513};
  std::vector<int64_t> input4{16, 512, 12, 513};
  std::vector<int64_t> input5{4};
  std::vector<int64_t> input6{4};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{192, 2, 256, 513};

  std::vector<int32_t> dst_size_vec{16, 512, 12, 513};
  std::vector<int32_t> dst_stride_vec{3151872, 513, 262656, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{4};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT16, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT16, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "12 3151872 3151872 0 0 16 12 130560 513 262656 512 1 32 0 0 261744 2 0 497 512 16 2 2 \
255 3 130815 1569780 352 0 383 31 6156 513 32 1 0 0 1 0 0 ");
}


TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_Four_Dim_Batch_Data_Move) {
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{2 * 2 * 2 * (2 + 500 * 1024)};
  std::vector<int64_t> input4{2, 2, 2, 2 + 500 * 1024};
  std::vector<int64_t> input5{4};
  std::vector<int64_t> input6{4};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{2 * 2 * 2 * (2 + 500 * 1024)};

  std::vector<int32_t> dst_size_vec{2, 2, 2, 2 + 500 * 1024};
  std::vector<int32_t> dst_stride_vec{((2 + 500 * 1024 + 1) * 2 + 1) * 2 + 1,
                                      (2 + 500 * 1024 + 1) * 2 + 1, 2 + 500 * 1024 + 1, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{4};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "43 512002 512003 0 1 2 8 65432 512002 8 0 53978 8179 6748 215912 0 6747 0 2 0 0 0 0 0 0 0 1 0 4 \
1 0 0 0 32 2 2048008 2048015 2 1024004 1024007 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_test_Three_Dim_Batch_Data_Move) {
  using namespace ut_util;
  std::string compileInfo = "{\"vars\": {\"full_core_num\": 32, \"ub_size\": 262144}}";
  std::vector<int64_t> input0{2 * 2 * (2 + 500 * 1024)};
  std::vector<int64_t> input4{2, 2, 2 + 500 * 1024};
  std::vector<int64_t> input5{3};
  std::vector<int64_t> input6{3};
  std::vector<int64_t> input7{1};
  std::vector<int64_t> output0{2 * 2 * (2 + 500 * 1024)};

  std::vector<int32_t> dst_size_vec{2, 2, 2 + 500 * 1024};
  std::vector<int32_t> dst_stride_vec{(2 + 500 * 1024 + 1) * 2 + 1, 2 + 500 * 1024 + 1, 1};
  std::vector<int32_t> dst_offset_vec{0};

  std::vector<int64_t> input_shape{3};
  std::vector<int64_t> offset_shape{1};

  // runtime 2.0
  auto view_copy_op = ge::op::ViewCopy("ViewCopy");
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, dst, input0, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_size, input_shape, DT_INT32, FORMAT_ND, dst_size_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_stride, input_shape, DT_INT32, FORMAT_ND, dst_stride_vec);
  TENSOR_INPUT_WITH_SHAPE_AND_CONST_VALUE(view_copy_op, dst_storage_offset, offset_shape,
                                          DT_INT32, FORMAT_ND, dst_offset_vec);
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src, input4, DT_FLOAT, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_size, input5, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_stride, input6, DT_INT32, FORMAT_ND, {});
  TENSOR_INPUT_WITH_SHAPE(view_copy_op, src_storage_offset, input7, DT_INT32, FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(view_copy_op, dst, output0, DT_FLOAT, FORMAT_ND, {});

  Runtime2TestParam op_param;
  op_param.input_const = {false, true, true, true, false, false, false, false};
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ViewCopyCompileInfo info;
  EXPECT_EQ(TilingParseTest("ViewCopy", compileInfo, &info), ge::GRAPH_SUCCESS);
  TilingTest(view_copy_op, &info, tilingdata, op_param);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "23 512002 512003 0 1 2 8 65432 512002 8 0 53978 8179 6748 215912 0 6747 0 2 0 0 0 0 0 0 0 1 0 4 \
1 0 0 0 32 1 0 0 2 1024004 1024007 ");
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_int32) {
  // dst = [64, 64, 1001, 1], dst_size = [1, 58, 64], dst_strides = [1, 1, 1001], dst_offset = 633
  // src = [1, 58, 64], src_size = [1, 58, 64], src_strides = [3712, 64, 1], src_offset = 0
  // input shape
  gert::StorageShape dst_shape = {{64, 64, 1001, 1}, {64, 64, 1001, 1}};
  gert::StorageShape dst_size_shape = {{3}, {3}};
  gert::StorageShape dst_strides_shape = {{3}, {3}};
  gert::StorageShape dst_offset_shape = {{1}, {1}};
  gert::StorageShape src_shape = {{1, 58, 64}, {1, 58, 64}};
  gert::StorageShape src_size_shape = {{3}, {3}};
  gert::StorageShape src_strides_shape = {{3}, {3}};
  gert::StorageShape src_offset_shape = {{1}, {1}};

  int32_t dst_size[3] = {1, 58, 64};
  int32_t dst_strides[3] = {1, 1, 1001};
  int32_t dst_offset[1] = {633};
  int32_t src_size[3] = {1, 58, 64};
  int32_t src_strides[3] = {3712, 64, 1};
  int32_t src_offset[1] = {0};
  std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
  SetConstInput(1, DT_INT32, dst_size, 3, const_tensors);
  SetConstInput(2, DT_INT32, dst_strides, 3, const_tensors);
  SetConstInput(3, DT_INT32, dst_offset, 1, const_tensors);
  SetConstInput(5, DT_INT32, src_size, 3, const_tensors);
  SetConstInput(6, DT_INT32, src_strides, 3, const_tensors);
  SetConstInput(7, DT_INT32, src_offset, 1, const_tensors);

  string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();

  // compile info
  optiling::ViewCopyCompileInfo compile_info;

  std::string op_type("ViewCopy");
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
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
  
  ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector *>(workspace_size_holer.get());
  ASSERT_NE(param, nullptr);
  auto holder = gert::TilingContextFaker()
                    .NodeIoNum(8, 1)
                    .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                    .InputShapes({&dst_shape,
                                  &dst_size_shape,
                                  &dst_strides_shape,
                                  &dst_offset_shape,
                                  &src_shape,
                                  &src_size_shape,
                                  &src_strides_shape,
                                  &src_offset_shape})
                    .OutputShapes({&dst_shape})
                    .CompileInfo(&compile_info)
                    .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                    .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(7, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeAttrs({})
                    .ConstInput(const_tensors)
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
  EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

  // todo check tiling result
  auto tiling_key = tiling_context->GetTilingKey();
  auto block_dim = tiling_context->GetBlockDim();
  auto raw_tiling_data = tiling_context->GetRawTilingData();
  auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());
  string expect = "4429710855 1024 633 0 4 1 15 1 58 15 1 0 0 0 0 0 0 0 0 0 256 64 1 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 1099511627777 0 0 0 0 0 0 0 1 4 1 1001 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 274877906948 0 0 0 0 0 0 1 1001 0 0 0 0 0 0 64 1 0 0 0 0 0 0 0 1 ";

  EXPECT_EQ(tiling_data_result, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_int64) {
  // dst = [1024, 256, 512], dst_size = [3, 7, 13, 2048], dst_strides = [4096 * 15 * 9, 4096 * 15, 4096, 1], dst_offset = 0
  // src = [1024, 64, 128], src_size = [3, 7, 13, 2048], src_strides = [2048 * 13 * 7, 2048 * 13, 2048, 1], src_offset = 0
  // input shape
  gert::StorageShape dst_shape = {{1024, 256, 512}, {1024, 256, 512}};
  gert::StorageShape dst_size_shape = {{4}, {4}};
  gert::StorageShape dst_strides_shape = {{4}, {4}};
  gert::StorageShape dst_offset_shape = {{1}, {1}};
  gert::StorageShape src_shape = {{1024, 64, 128}, {1024, 64, 128}};
  gert::StorageShape src_size_shape = {{4}, {4}};
  gert::StorageShape src_strides_shape = {{4}, {4}};
  gert::StorageShape src_offset_shape = {{1}, {1}};

  int64_t dst_size[4] = {3, 7, 13, 2048};
  int64_t dst_strides[4] = {4096 * 15 * 9, 4096 * 15, 4096, 1};
  int64_t dst_offset[1] = {0};
  int64_t src_size[4] = {3, 7, 13, 2048};
  int64_t src_strides[4] = {2048 * 13 * 7, 2048 * 13, 2048, 1};
  int64_t src_offset[1] = {0};
  std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> const_tensors;
  SetConstInput(1, DT_INT64, dst_size, 4, const_tensors);
  SetConstInput(2, DT_INT64, dst_strides, 4, const_tensors);
  SetConstInput(3, DT_INT64, dst_offset, 1, const_tensors);
  SetConstInput(5, DT_INT64, src_size, 4, const_tensors);
  SetConstInput(6, DT_INT64, src_strides, 4, const_tensors);
  SetConstInput(7, DT_INT64, src_offset, 1, const_tensors);

  string compile_info_string = R"({
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                          "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false,
                          "UB_SIZE": 196608, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                          "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                          "CORE_NUM": 40}
                          })";
  map<string, string> soc_infos;
  map<string, string> aicore_spec;
  map<string, string> intrinsics;
  std::map<std::string, std::string> soc_version_infos = {{"Short_SoC_version", "Ascend910_95"}};
  GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

  // platform info
  fe::PlatFormInfos platform_info;
  platform_info.Init();

  // compile info
  optiling::ViewCopyCompileInfo compile_info;

  std::string op_type("ViewCopy");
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
  kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);

  ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
  // tilingFunc simulate
  auto param = gert::TilingData::CreateCap(4096);
  auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
  auto ws_size = reinterpret_cast<gert::ContinuousVector *>(workspace_size_holer.get());
  ASSERT_NE(param, nullptr);
  auto holder = gert::TilingContextFaker()
                    .NodeIoNum(8, 1)
                    .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1})
                    .InputShapes({&dst_shape,
                                  &dst_size_shape,
                                  &dst_strides_shape,
                                  &dst_offset_shape,
                                  &src_shape,
                                  &src_size_shape,
                                  &src_strides_shape,
                                  &src_offset_shape})
                    .OutputShapes({&dst_shape})
                    .CompileInfo(&compile_info)
                    .PlatformInfo(reinterpret_cast<char *>(&platform_info))
                    .NodeInputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(3, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(4, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(5, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(6, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeInputTd(7, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeOutputTd(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND)
                    .NodeAttrs({})
                    .ConstInput(const_tensors)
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
  EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);

  // todo check tiling result
  auto tiling_key = tiling_context->GetTilingKey();
  auto block_dim = tiling_context->GetBlockDim();
  auto raw_tiling_data = tiling_context->GetRawTilingData();
  auto tiling_data_result = to_string<int64_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize());

  string expect = "1970333429006376 2251821288718342 2251821289046024 4295491592 98304 0 0 6 2 63 3 13 3 21 3 1 0 0 0 0 0 0 0 186368 26624 12288 2048 1 0 0 0 0 0 4294967297 4294967297 4294967297 52776558133249 0 0 0 0 0 0 0 1 552960 61440 24576 4096 1 0 0 0 0 0 4294967297 4294967297 4294967297 8796093022214 0 0 0 0 0 0 4096 1 0 0 0 0 0 0 2048 1 0 0 0 0 0 0 0 1 148 ";
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_bf16_1dim) {
  gert::StorageShape dst_shape = {{50}, {50}};
  gert::StorageShape src_shape = {{50, 4}, {50, 4}};

  int32_t dst_src_size[1] = {50};
  int32_t dst_strides[1] = {1};
  int32_t src_strides[1] = {4};
  string expect = "134743815 98304 0 0 50 1 1 1 50 1 1 0 0 0 0 0 0 0 0 0 200 4 0 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 214748364801 0 0 0 0 0 0 0 4 50 1 0 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 214748364801 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 ";
  ExecuteTestCase(ge::DT_BF16, dst_shape, 1, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_fp16_2dim) {
  gert::StorageShape dst_shape = {{50, 50}, {50, 50}};
  gert::StorageShape src_shape = {{50, 50, 2}, {50, 50, 2}};

  int32_t dst_src_size[2] = {50, 50};
  int32_t dst_strides[2] = {50, 1};
  int32_t src_strides[2] = {100, 2};
  string expect = "134743814 768 0 0 6 1 9 1 50 9 1 0 0 0 0 0 0 0 0 0 600 100 2 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 214748364806 0 0 0 0 0 0 100 2 300 50 1 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 1288490188801 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 50 1 ";
  ExecuteTestCase(ge::DT_FLOAT16, dst_shape, 2, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_fp32_3dim) {
  gert::StorageShape dst_shape = {{50, 1, 2}, {50, 1, 2}};
  gert::StorageShape src_shape = {{50, 1, 9}, {50, 1, 9}};

  int32_t dst_src_size[3] = {50, 1, 2};
  int32_t dst_strides[3] = {2, 2, 1};
  int32_t src_strides[3] = {9, 9, 1};
  string expect = "134743814 768 0 0 24 1 3 1 50 3 1 0 0 0 0 0 0 0 0 0 216 9 1 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 8589934616 0 0 0 0 0 0 9 1 48 2 1 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 206158430209 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 2 1 ";
  ExecuteTestCase(ge::DT_FLOAT, dst_shape, 3, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_uint8_4dim) {
  gert::StorageShape dst_shape = {{16, 18, 20, 20}, {16, 18, 20, 20}};
  gert::StorageShape src_shape = {{16, 9, 20, 20}, {16, 9, 20, 20}};

  int32_t dst_src_size[4] = {16, 9, 20, 20};
  int32_t dst_strides[4] = {7200, 400, 20, 1};
  int32_t src_strides[4] = {3600, 400, 20, 1};
  string expect = "1 1 1 3072 528 2 0 0 16 3600 0 0 7200 1 0 0 ";
  ExecuteTestCase(ge::DT_UINT8, dst_shape, 4, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_int8_5dim) {
  gert::StorageShape dst_shape = {{8, 2, 18, 20, 20}, {8, 2, 18, 20, 20}};
  gert::StorageShape src_shape = {{8, 2, 9, 22, 20}, {8, 2, 9, 22, 20}};

  int32_t dst_src_size[5] = {8, 1, 9, 20, 20};
  int32_t dst_strides[5] = {3600, 3600, 400, 20, 1};
  int32_t src_strides[5] = {7920, 3960, 440, 20, 1};
  string expect = "134743814 3072 0 0 4 1 24 2 9 3 3 1 0 0 0 0 0 0 0 0 7920 1760 440 20 1 0 0 0 0 0 4294967297 4294967297 4294967297 1717986918404 0 0 0 0 0 0 440 1 3600 1600 400 20 1 0 0 0 0 0 4294967297 4294967297 4294967297 6871947673601 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 400 1 ";
  ExecuteTestCase(ge::DT_INT8, dst_shape, 5, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_uint16_6dim) {
  gert::StorageShape dst_shape = {{128, 32, 30, 67, 3, 4}, {128, 32, 30, 67, 3, 4}};
  gert::StorageShape src_shape = {{128, 32, 25, 67, 3, 4}, {128, 32, 25, 67, 3, 4}};

  int32_t dst_src_size[6] = {128, 32, 25, 67, 3, 4};
  int32_t dst_strides[6] = {771840, 24120, 804, 12, 4, 1};
  int32_t src_strides[6] = {804000, 25125, 1005, 15, 5, 1};
  string expect = "134743812 98304 0 0 15 205 8192 3 25 2 64 2 1 0 0 0 0 0 0 0 804000 25125 15075 1005 15 5 1 0 0 0 4294967297 4294967297 287762808847 17179869187 0 0 0 0 1005 15 5 1 771840 24120 12060 804 12 4 1 0 0 0 4294967297 4294967297 4294967297 51797305589761 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 804 12 4 1 ";
  ExecuteTestCase(ge::DT_UINT16, dst_shape, 6, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_int16_7dim) {
  gert::StorageShape dst_shape = {{64, 4, 3, 2, 2, 2, 2}, {64, 4, 3, 2, 2, 2, 2}};
  gert::StorageShape src_shape = {{64, 4, 3, 5, 2, 3, 2}, {64, 4, 3, 5, 2, 3, 2}};

  int32_t dst_src_size[7] = {32, 4, 3, 2, 2, 2, 2};
  int32_t dst_strides[7] = {192, 48, 16, 8, 4, 2, 1};
  int32_t src_strides[7] = {720, 180, 60, 12, 6, 2, 1};
  string expect = "134743811 3072 0 0 4 1 32 2 4 1 1 1 0 0 0 0 0 0 0 0 720 720 180 60 12 6 2 1 0 0 4294967297 17179869185 8589934595 17179869186 0 0 0 180 60 12 6 1 192 192 48 16 8 4 2 1 0 0 4294967297 4294967297 4294967297 824633720833 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 48 16 8 4 1 ";
  ExecuteTestCase(ge::DT_INT16, dst_shape, 7, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_uint32_8dim) {
  gert::StorageShape dst_shape = {{64, 4, 3, 2, 2, 2, 2, 2}, {64, 4, 3, 2, 2, 2, 2, 2}};
  gert::StorageShape src_shape = {{64, 4, 3, 5, 2, 2, 3, 2}, {64, 4, 3, 5, 2, 2, 3, 2}};

  int32_t dst_src_size[8] = {32, 4, 3, 2, 2, 2, 2, 2};
  int32_t dst_strides[8] = {384, 96, 32, 16, 8, 4, 2, 1};
  int32_t src_strides[8] = {1440, 360, 120, 24, 12, 6, 2, 1};
  string expect = "134743810 6144 0 0 4 1 32 2 4 1 1 1 0 0 0 0 0 0 0 0 1440 1440 360 120 24 12 6 2 1 0 4294967297 12884901892 8589934594 17179869186 0 0 360 120 24 12 6 1 384 384 96 32 16 8 4 2 1 0 4294967297 4294967297 4294967297 1649267441665 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 96 32 16 8 4 1 ";
  ExecuteTestCase(ge::DT_UINT32, dst_shape, 8, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_uint64_4dim) {
  gert::StorageShape dst_shape = {{32, 27, 12, 12}, {32, 27, 12, 12}};
  gert::StorageShape src_shape = {{32, 9, 12, 12}, {32, 9, 12, 12}};

  int32_t dst_src_size[4] = {32, 9, 12, 12};
  int32_t dst_strides[4] = {3888, 144, 12, 1};
  int32_t src_strides[4] = {1296, 144, 12, 1};
  string expect = "0 1 1 1 1 32 0 0 32 1296 0 0 3888 1 0 0 ";
  ExecuteTestCase(ge::DT_UINT64, dst_shape, 4, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_bool_4dim) {
  gert::StorageShape dst_shape = {{32, 27, 12, 12}, {32, 27, 12, 12}};
  gert::StorageShape src_shape = {{32, 9, 12, 12}, {32, 9, 12, 12}};

  int32_t dst_src_size[4] = {32, 9, 12, 12};
  int32_t dst_strides[4] = {3888, 144, 12, 1};
  int32_t src_strides[4] = {1296, 144, 12, 1};
  string expect = "0 1 1 1 1 32 0 0 32 1296 0 0 3888 1 0 0 ";
  ExecuteTestCase(ge::DT_BOOL, dst_shape, 4, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim1_b32) {
  gert::StorageShape dst_shape = {{32}, {32}};
  gert::StorageShape src_shape = {{32}, {32}};

  int32_t dst_src_size[1] = {32};
  int32_t dst_strides[1] = {1};
  int32_t src_strides[1] = {1};
  ge::DataType dtype = ge::DT_INT32;
  int64_t dim = 1;
  string expect = "0 1 1 32 32 1 0 0 32 0 0 0 1 0 0 0 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim2_b16) {
  gert::StorageShape dst_shape = {{1, 500}, {1, 500}};
  gert::StorageShape src_shape = {{500, 4}, {500, 4}};

  int32_t dst_src_size[2] = {1, 500};
  int32_t dst_strides[2] = {500, 1};
  int32_t src_strides[2] = {2000, 4};
  ge::DataType dtype = ge::DT_INT16;
  int64_t dim = 2;
  string expect = "134743815 98304 0 0 500 1 1 1 500 1 1 0 0 0 0 0 0 0 0 0 2000 4 0 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 2147483648001 0 0 0 0 0 0 0 4 500 1 0 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 2147483648001 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim2_b8) {
  gert::StorageShape dst_shape = {{75, 2}, {75, 2}};
  gert::StorageShape src_shape = {{75, 4}, {75, 4}};

  int32_t dst_src_size[2] = {75, 2};
  int32_t dst_strides[2] = {2, 1};
  int32_t src_strides[2] = {4, 1};
  ge::DataType dtype = ge::DT_INT8;
  int64_t dim = 2;
  string expect = "134743814 768 0 0 24 1 4 1 75 4 1 0 0 0 0 0 0 0 0 0 96 4 1 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 8589934616 0 0 0 0 0 0 4 1 48 2 1 0 0 0 0 0 0 0 4294967297 4294967297 4294967297 206158430209 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 2 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim3_b8) {
  gert::StorageShape dst_shape = {{2, 120, 2}, {2, 120, 2}};
  gert::StorageShape src_shape = {{2, 120, 5}, {2, 120, 5}};

  int32_t dst_src_size[3] = {2, 120, 2};
  int32_t dst_strides[3] = {240, 2, 1};
  int32_t src_strides[3] = {600, 5, 1};
  ge::DataType dtype = ge::DT_INT8;
  int64_t dim = 3;
  string expect = "134743814 768 0 0 24 1 10 2 120 5 5 1 0 0 0 0 0 0 0 0 600 120 5 1 0 0 0 0 0 0 4294967297 4294967297 4294967297 8589934616 0 0 0 0 0 0 5 1 240 48 2 1 0 0 0 0 0 0 4294967297 4294967297 4294967297 206158430209 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 2 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim4_b16) {
  gert::StorageShape dst_shape = {{3,50, 1, 2}, {3,50, 1, 2}};
  gert::StorageShape src_shape = {{3,50, 1, 9}, {3,50, 1, 9}};

  int32_t dst_src_size[4] = {2, 50, 1, 2};
  int32_t dst_strides[4] = {100, 2, 2, 1};
  int32_t src_strides[4] = {450, 9, 9, 1};
  ge::DataType dtype = ge::DT_INT16;
  int64_t dim = 4;
  string expect = "134743814 768 0 0 24 1 6 2 50 3 3 1 0 0 0 0 0 0 0 0 450 216 9 1 0 0 0 0 0 0 4294967297 4294967297 4294967297 8589934616 0 0 0 0 0 0 9 1 100 48 2 1 0 0 0 0 0 0 4294967297 4294967297 4294967297 206158430209 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 2 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim5_b32) {
  gert::StorageShape dst_shape = {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}};
  gert::StorageShape src_shape = {{5, 2, 2, 2, 2}, {5, 2, 2, 2, 2}};

  int32_t dst_src_size[5] = {2, 2, 2, 2, 2};
  int32_t dst_strides[5] = {16, 8, 4, 2, 1};
  int32_t src_strides[5] = {24, 12, 6, 2, 1};
  ge::DataType dtype = ge::DT_INT32;
  int64_t dim = 5;
  string expect = "134743812 98304 0 0 2 1 1 1 2 1 1 0 0 0 0 0 0 0 0 0 48 24 12 6 2 1 0 0 0 0 4294967297 4294967297 8589934594 17179869186 0 0 0 0 24 12 6 1 32 16 8 4 2 1 0 0 0 0 4294967297 4294967297 4294967297 137438953473 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 16 8 4 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_dim8_b32) {
  gert::StorageShape dst_shape = {{2, 4, 3, 2, 2, 2, 2, 2}, {2, 4, 3, 2, 2, 2, 2, 2}};
  gert::StorageShape src_shape = {{2, 4, 3, 5, 2, 2, 3, 2}, {2, 4, 3, 5, 2, 2, 3, 2}};

  int32_t dst_src_size[8] = {2, 4, 3, 2, 2, 2, 2, 2};
  int32_t dst_strides[8] = {384, 96, 32, 16, 8, 4, 2, 1};
  int32_t src_strides[8] = {1440, 360, 120, 24, 12, 6, 2, 1};
  ge::DataType dtype = ge::DT_INT32;
  int64_t dim = 8;
  string expect = "134743812 768 0 0 1 1 24 3 3 3 12 3 1 0 0 0 0 0 0 0 1440 360 120 120 24 12 6 2 1 0 4294967297 4294967297 8589934594 17179869186 0 0 0 0 24 12 6 1 384 96 32 32 16 8 4 2 1 0 4294967297 4294967297 4294967297 137438953473 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 16 8 4 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_ubdim0_b8) {
  gert::StorageShape dst_shape = {{4, 6, 8, 130}, {4, 6, 8, 130}};
  gert::StorageShape src_shape = {{2, 3, 4, 65}, {2, 3, 4, 65}};

  int32_t dst_src_size[4] = {2, 3, 4, 65};
  int32_t dst_strides[4] = {1589, 529, 66, 1};
  int32_t src_strides[4] = {780, 260, 65, 1};
  ge::DataType dtype = ge::DT_INT8;
  int64_t dim = 4;
  string expect = "1 1 1 2 1 2 0 0 2 3 4 65 1589 529 66 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_ubdim1_b16) {
  gert::StorageShape dst_shape = {{4, 8192, 16, 130}, {4, 8192, 16, 130}};
  gert::StorageShape src_shape = {{2, 4096, 4, 65}, {2, 4096, 4, 65}};

  int32_t dst_src_size[4] = {2, 4096, 4, 65};
  int32_t dst_strides[4] = {2166785, 529, 66, 1};
  int32_t src_strides[4] = {1064960, 260, 65, 1};
  ge::DataType dtype = ge::DT_INT16;
  int64_t dim = 4;
  string expect = "1 2 2 153 118 27 0 0 2 4096 4 65 2166785 529 66 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_ubdim2_b32) {
  gert::StorageShape dst_shape = {{4, 6, 8192, 130}, {4, 6, 8192, 130}};
  gert::StorageShape src_shape = {{2, 3, 2048, 65}, {2, 3, 2048, 65}};

  int32_t dst_src_size[4] = {2, 3, 2048, 65};
  int32_t dst_strides[4] = {811012, 270337, 66, 1};
  int32_t src_strides[4] = {399360, 133120, 65, 1};
  ge::DataType dtype = ge::DT_INT32;
  int64_t dim = 4;
  string expect = "2 2 2 341 2 7 0 0 2 3 2048 65 811012 270337 66 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_ubdim3_b64) {
  gert::StorageShape dst_shape = {{4, 6, 16, 532480}, {4, 6, 16, 532480}};
  gert::StorageShape src_shape = {{2, 3, 4, 266240}, {2, 3, 4, 266240}};

  int32_t dst_src_size[4] = {2, 3, 4, 266240};
  int32_t dst_strides[4] = {6389788, 2129929, 266241, 1};
  int32_t src_strides[4] = {3194880, 1064960, 266240, 1};
  ge::DataType dtype = ge::DT_INT64;
  int64_t dim = 4;
  string expect = "3 14 10 12288 8192 22 0 0 2 3 4 266240 6389788 2129929 266241 1 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_dstdim0_b8) {
  gert::StorageShape dst_shape = {{532480}, {532480}};
  gert::StorageShape src_shape = {{266240}, {266240}};

  int32_t dst_src_size[1] = {266240};
  int32_t dst_strides[1] = {1};
  int32_t src_strides[1] = {1};
  ge::DataType dtype = ge::DT_INT8;
  int64_t dim = 1;
  string expect = "0 1 1 12288 8192 22 0 0 266240 0 0 0 1 0 0 0 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_dstdim1_b16) {
  gert::StorageShape dst_shape = {{532480, 65}, {532480, 65}};
  gert::StorageShape src_shape = {{266240, 65}, {266240, 65}};

  int32_t dst_src_size[2] = {266240, 65};
  int32_t dst_strides[2] = {66, 1};
  int32_t src_strides[2] = {65, 1};
  ge::DataType dtype = ge::DT_INT16;
  int64_t dim = 2;
  string expect = "0 11 5 614 378 434 0 0 266240 65 0 0 66 1 0 0 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}

TEST_F(ViewCopyTilingTest, ViewCopy_tiling_ascendc_pure_move_dstdim3_b32) {
  gert::StorageShape dst_shape = {{532480, 2, 65}, {532480, 2, 65}};
  gert::StorageShape src_shape = {{266240, 2, 65}, {266240, 2, 65}};

  int32_t dst_src_size[3] = {266240, 2, 65};
  int32_t dst_strides[3] = {133, 66, 1};
  int32_t src_strides[3] = {130, 65, 1};
  ge::DataType dtype = ge::DT_INT32;
  int64_t dim = 3;
  string expect = "0 40 7 170 20 1567 0 0 266240 2 65 0 133 66 1 0 ";
  ExecuteTestCase(dtype, dst_shape, dim, src_shape, dst_src_size, dst_strides, src_strides, expect);
}
