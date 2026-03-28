/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * CANN Open Software License Agreement Version 2.0
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atanh_tiling_data.h"

namespace AtanhUT {
using namespace std;
using namespace ge;
using namespace gert;
static const std::string OP_NAME = "Atanh";

struct AtanhTestParam {
    std::string caseName;
    std::initializer_list<int64_t> xShape;
    ge::DataType xDtype;
    ge::Format xFormat;
    std::initializer_list<int64_t> yShape;
    ge::DataType yDtype;
    ge::Format yFormat;
    std::string socVersion;
    ge::graphStatus status;
    uint64_t expectTilingKey;
    std::string expectTilingData;
    std::vector<size_t> expectWorkspaces;
    uint64_t maxAIVNum;
    uint64_t ubSize;
    uint64_t tilingDataMaxSize;
};

// TilingKey 计算说明:
// float (DT_FLOAT=0): dTypeX=0 -> key base
// float16 (DT_FLOAT16=1): dTypeX=1
// BUFFER_MODE=0 (single), BUFFER_MODE=1 (double)
// key = ASCENDC_TPL_SEL_PARAM encoded value

static AtanhTestParam testCases[] = {
    // float32, shape [32, 4, 4, 4] = 2048 elements
    // blockFactor = CeilDiv(2048, 64) = 32
    // ubFactor: ubSize=262144, typeSize=4, bufferNum=6(double), FloorDiv(262144/4, 6)=10922, FloorAlign(10922, 8)=10920
    {"atanh_fp32_basic", {32, 4, 4, 4}, ge::DT_FLOAT, ge::FORMAT_ND,
     {32, 4, 4, 4}, ge::DT_FLOAT, ge::FORMAT_ND, "Ascend910B",
     ge::GRAPH_SUCCESS, 256UL, "2048 32 10912 ", {0}, 64, 262144, 4096},

    // float16, shape [32, 4, 4, 4] = 2048 elements
    {"atanh_fp16_basic", {32, 4, 4, 4}, ge::DT_FLOAT16, ge::FORMAT_ND,
     {32, 4, 4, 4}, ge::DT_FLOAT16, ge::FORMAT_ND, "Ascend910B",
     ge::GRAPH_SUCCESS, 257UL, "2048 32 21824 ", {0}, 64, 262144, 4096},
};

class AtanhTilingTest : public testing::TestWithParam<AtanhTestParam> {
protected:
    static void SetUpTestCase() {
        std::cout << "AtanhTilingTest SetUp." << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "AtanhTilingTest TearDown." << std::endl;
    }
};

struct AtanhCompileInfo {} compileInfo;

static void TestOneParamCase(const AtanhTestParam& param)
{
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;
    gert::StorageShape xShape = {param.xShape, param.xShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensorDesc_(
        {{xShape, param.xDtype, param.xFormat}});
    std::vector<gert::TilingContextPara::TensorDescription> outputTensorDesc_(
        {{yShape, param.yDtype, param.yFormat}});
    std::vector<gert::TilingContextPara::OpAttr> attrs_;
    gert::TilingContextPara tilingContextPara(
        OP_NAME,
        inputTensorDesc_,
        outputTensorDesc_,
        attrs_,
        &compileInfo,
        param.maxAIVNum,
        param.ubSize,
        param.tilingDataMaxSize);
    ExecuteTestCase(tilingContextPara, param.status, param.expectTilingKey,
                    param.expectTilingData, param.expectWorkspaces);
}

TEST_P(AtanhTilingTest, tiling_test)
{
    const AtanhTestParam& param = GetParam();
    TestOneParamCase(param);
}

INSTANTIATE_TEST_SUITE_P(
    AtanhTilingTests,
    AtanhTilingTest,
    testing::ValuesIn(testCases));

} // namespace AtanhUT
