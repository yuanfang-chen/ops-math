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
 * \file test_nan_to_num_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "../../../../op_host/arch35/nan_to_num_tiling_arch35.h"

using namespace std;

class NanToNumTiling : public testing::Test {
protected:
    static void SetUpTestCase() {
      std::cout << "NanToNumTiling SetUp" << std::endl;
    }

    static void TearDownTestCase() {
      std::cout << "NanToNumTiling TearDown" << std::endl;
    }
};

static string to_string(const std::stringstream &tiling_data) {
  auto data = tiling_data.str();
  string result;
  int32_t tmp = 0;
  for (size_t i = 0; i < data.length(); i += sizeof(int32_t)) {
    memcpy(&tmp, data.c_str() + i, sizeof(tmp));
    result += std::to_string(tmp);
    result += " ";
  }

  return result;
}

using namespace ge;
using namespace ut_util;

TEST_F(NanToNumTiling, NanToNumTiling_case1) {

  std::string compileInfo = R"({ "_base_info": {"000": [48, 4, 16360, 8168]},
                            "_is_const_shapes": false, "_max_out_dtype_num": 8,
                            "_only_const_tiling": true, "_ub_factor_align": 128,
                            "_int64_mode": false, "_ub_block_size": 32,
                            "_inputs_ele_in_block": [16], "_elewise_disable_fuse": false,
                            "_is_pure_elewise": true, "_enable_fractal_format": false,
                            "_pattern": "ElemWise"})";

  std::vector<int64_t> input{7};
  std::vector<int64_t> output{7};
  ge::DataType in_dtype = ge::DT_FLOAT;

  auto opParas = op::NanToNum("NanToNum");
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input, in_dtype, ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, y, output, in_dtype, ge::FORMAT_ND, {});

  opParas.SetAttr("nan", 0);
  opParas.SetAttr("posinf", 100);
  opParas.SetAttr("neginf", -100);

  // do tilling 2.0, get runInfo
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ElewiseCompileInfo info;
  EXPECT_EQ(TilingParseTest("NanToNum", compileInfo, &info), ge::GRAPH_SUCCESS);
  Runtime2TestParam param{{"nan", "posinf", "neginf"}};
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata, param), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "0 0 7 0 7 0 0 100 -100 ");
}

TEST_F(NanToNumTiling, NanToNumTiling_case2) {

  std::string compileInfo = R"({"_base_info": {"000": [48, 2, 32720, 16336]},
                                "_is_const_shapes": false, "_max_out_dtype_num": 16,
                                "_only_const_tiling": true, "_ub_factor_align": 128,
                                "_int64_mode": false, "_ub_block_size": 32,
                                "_inputs_ele_in_block": [16], "_elewise_disable_fuse": false,
                                "_is_pure_elewise": true, "_enable_fractal_format": false,
                                "_pattern": "ElemWise"})";

  std::vector<int64_t> input{20};
  std::vector<int64_t> output{20};
  ge::DataType in_dtype = ge::DT_FLOAT16;

  auto opParas = op::NanToNum("NanToNum");
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input, in_dtype, ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, y, output, in_dtype, ge::FORMAT_ND, {});

  opParas.SetAttr("nan", 0);
  opParas.SetAttr("posinf", 100);
  opParas.SetAttr("neginf", -100);

  // do tilling 2.0, get runInfo
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ElewiseCompileInfo info;
  EXPECT_EQ(TilingParseTest("NanToNum", compileInfo, &info), ge::GRAPH_SUCCESS);
  Runtime2TestParam param{{"nan", "posinf", "neginf"}};
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata, param), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "0 0 20 0 20 0 0 0 64511 ");
}

TEST_F(NanToNumTiling, NanToNumTiling_case3) {

  std::string compileInfo = R"({"_base_info": {"000": [48, 4, 16360, 8168]},
                                "_is_const_shapes": false, "_max_out_dtype_num": 8,
                                "_only_const_tiling": true, "_ub_factor_align": 128,
                                "_int64_mode": false, "_ub_block_size": 32,
                                "_inputs_ele_in_block": [16], "_elewise_disable_fuse": false,
                                "_is_pure_elewise": true, "_enable_fractal_format": false,
                                "_pattern": "ElemWise"})";

  std::vector<int64_t> input{7};
  std::vector<int64_t> output{7};
  ge::DataType in_dtype = ge::DT_FLOAT;

  auto opParas = op::NanToNum("NanToNum");
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input, in_dtype, ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, y, output, in_dtype, ge::FORMAT_ND, {});

  // do tilling 2.0, get runInfo
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ElewiseCompileInfo info;
  EXPECT_EQ(TilingParseTest("NanToNum", compileInfo, &info), ge::GRAPH_SUCCESS);
  Runtime2TestParam param{{"nan", "posinf", "neginf"}};
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata, param), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "0 0 7 0 7 0 0 2139095039 -8388609 ");
}

TEST_F(NanToNumTiling, NanToNumTiling_case4) {

  std::string compileInfo = R"({"_base_info": {"000": [48, 2, 32720, 16336]},
                                "_is_const_shapes": false, "_max_out_dtype_num": 16,
                                "_only_const_tiling": true, "_ub_factor_align": 128,
                                "_int64_mode": false, "_ub_block_size": 32,
                                "_inputs_ele_in_block": [16], "_elewise_disable_fuse": false,
                                "_is_pure_elewise": true, "_enable_fractal_format": false,
                                "_pattern": "ElemWise"})";

  std::vector<int64_t> input{20};
  std::vector<int64_t> output{20};
  ge::DataType in_dtype = ge::DT_FLOAT16;

  auto opParas = op::NanToNum("NanToNum");
  TENSOR_INPUT_WITH_SHAPE(opParas, x, input, in_dtype, ge::FORMAT_ND, {});
  TENSOR_OUTPUT_WITH_SHAPE(opParas, y, output, in_dtype, ge::FORMAT_ND, {});

  // do tilling 2.0, get runInfo
  std::unique_ptr<uint8_t[]> tilingdata;
  optiling::ElewiseCompileInfo info;
  EXPECT_EQ(TilingParseTest("NanToNum", compileInfo, &info), ge::GRAPH_SUCCESS);
  Runtime2TestParam param{{"nan", "posinf", "neginf"}};
  EXPECT_EQ(TilingTest(opParas, &info, tilingdata, param), ge::GRAPH_SUCCESS);
  gert::TilingData* raw_tiling_data = reinterpret_cast<gert::TilingData*>(tilingdata.get());
  ASSERT_NE(raw_tiling_data, nullptr);
  EXPECT_EQ(to_string<int32_t>(raw_tiling_data->GetData(), raw_tiling_data->GetDataSize()),
            "0 0 20 0 20 0 0 31743 64511 ");
}
