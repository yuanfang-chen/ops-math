#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "register/op_tiling_registry.h"
#include "experiment_ops.h"
#include "test_common.h"
#include "common/utils/ut_op_util.h"
#include "common_unittest.h"
#include "../../../../op_host/arch35/strided_slice_v2_tiling_arch35.h"
#include "runtime/strided_slice.h"
#include "test_cube_util.h"
#include <register/op_tiling.h>
#include "toolchain/slog.h"
#include "framework/common/debug/ge_log.h"
#include "array_ops.h"
#include "selection_ops.h"

using namespace ge;
using namespace ut_util;

class StridedSliceV2TilingTest : public testing::Test
{
protected:
    static void SetUpTestCase()
    {
        std::cout << "StridedSliceV2TilingTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "StridedSliceV2TilingTest TearDown" << std::endl;
    }
};

static void InitPlatForm(fe::PlatFormInfos& platFormInfo, const std::string& socVersion)
{
    fe::OptionalInfos optionInfo;
    if (fe::PlatformInfoManager::GeInstance().InitializePlatformInfo() != ge::GRAPH_SUCCESS) {
        return;
    }

    if (fe::PlatformInfoManager::GeInstance().GetPlatformInfos(socVersion, platFormInfo, optionInfo) !=
        ge::GRAPH_SUCCESS) {
        return;
    }
}

static string TilingData2Str(const gert::TilingData* tiling_data)
{
    auto data = tiling_data->GetData();
    string result;
    for (size_t i = 0; i < tiling_data->GetDataSize(); i += sizeof(int64_t)) {
        result += std::to_string((reinterpret_cast<const int64_t*>(tiling_data->GetData())[i / sizeof(int64_t)]));
        result += " ";
    }

    return result;
}

template <typename T>
void SetConstInput(size_t const_index, ge::DataType dtype, T* const_data, int64_t data_size,
                   std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& const_tensors)
{
    std::unique_ptr<uint8_t[]> input_tensor_holder =
        std::unique_ptr<uint8_t[]>(new uint8_t[sizeof(gert::Tensor) + sizeof(T) * data_size]);
    auto input_tensor = reinterpret_cast<gert::Tensor*>(input_tensor_holder.get());
    gert::Tensor tensor({{data_size}, {data_size}},          // shape
                        {ge::FORMAT_ND, ge::FORMAT_ND, {}},  // format
                        gert::kFollowing,                    // placement
                        dtype,                               // dt
                        nullptr);
    std::memcpy(input_tensor, &tensor, sizeof(gert::Tensor));
    auto tensor_data = reinterpret_cast<T*>(input_tensor + 1);
    for (int64_t i = 0; i < data_size; i++) {
        tensor_data[i] = const_data[i];
    }
    input_tensor->SetData(gert::TensorData{tensor_data});
    auto pair = std::make_pair(const_index, std::move(input_tensor_holder));
    const_tensors.push_back(std::move(pair));
}

static void DoStridedSliceV2TilingCase(gert::StorageShape& xShape, gert::StorageShape& beginShape,
                                     gert::StorageShape& endShape, gert::StorageShape& axisShape, gert::StorageShape& stridesShape,
                                     gert::StorageShape& yShape,
                                     std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>>& ConstTensors,
                                     std::string& expectStr)
{
    fe::PlatFormInfos platformInfo;
    InitPlatForm(platformInfo, "Ascend910_9589");

    // compile info
    optiling::StridedSliceV2CompileInfo compileInfo;
    compileInfo.isAscendc = true;
    compileInfo.blockDim = 64;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    compileInfo.cacheLineSize = 256;
    std::string opType("StridedSliceV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(5, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1})
                      .InputShapes({&xShape, &beginShape, &endShape, &axisShape, &stridesShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"begin_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"end_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"ellipsis_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"new_axis_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"shrink_axis_mask", ge::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(ConstTensors)
                      .TilingData(param.get())
                      .Workspace(workspaceSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();

    //   workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
    auto tilingResult = TilingData2Str(tilingContext->GetRawTilingData());
    EXPECT_EQ(tilingResult, expectStr);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_001)
{
    gert::StorageShape xShape = {{64, 1600000}, {64, 1600000}};
    gert::StorageShape beginShape = {{2}, {2}};
    gert::StorageShape endShape = {{2}, {2}};
    gert::StorageShape axisShape = {{2}, {2}};
    gert::StorageShape stridesShape = {{2}, {2}};
    gert::StorageShape yShape = {{64, 1600000}, {64, 1600000}};

    int32_t begin[2] = {0, 20};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> ConstTensors;
    SetConstInput(1, ge::DT_INT32, begin, 2, ConstTensors);
    int32_t end[2] = {64, 1600000};
    SetConstInput(2, ge::DT_INT32, end, 2, ConstTensors);
    int32_t axis[2] = {1, 1};
    SetConstInput(3, ge::DT_INT32, axis, 2, ConstTensors);
    int32_t strides[2] = {2, 1};
    SetConstInput(4, ge::DT_INT32, strides, 2, ConstTensors);

    std::string expectStr =
        "1 0 30720 30720 131941395587072 2540 281474976841792 64 1599980 0 0 0 0 0 0 0 20 "
        "0 0 0 0 0 0 1 1 0 0 0 0 0 0 102400000 1600000 0 0 0 0 0 0 64 1 0 0 0 0 0 0 ";
    DoStridedSliceV2TilingCase(xShape, beginShape, endShape, axisShape, stridesShape, yShape, ConstTensors, expectStr);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_neg_001)
{
    gert::StorageShape xShape = {{102, 8552}, {102, 8552}};
    gert::StorageShape beginShape = {{2}, {2}};
    gert::StorageShape endShape = {{2}, {2}};
    gert::StorageShape axisShape = {{2}, {2}};
    gert::StorageShape stridesShape = {{2}, {2}};
    gert::StorageShape yShape = {{84, 7599}, {84, 7599}};

    int32_t begin[2] = {18, 7599};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> ConstTensors;
    SetConstInput(1, ge::DT_INT32, begin, 2, ConstTensors);
    int32_t end[2] = {102, 0};
    SetConstInput(2, ge::DT_INT32, end, 2, ConstTensors);
    int32_t axis[2] = {0, 1};
    SetConstInput(3, ge::DT_INT32, axis, 2, ConstTensors);
    int32_t strides[2] = {1, -1};
    SetConstInput(4, ge::DT_INT32, strides, 2, ConstTensors);

    std::string expectStr = "2 0 17104 15198 8589996032 0 131114 84 7599 0 0 0 0 0 0 18 7599 0 0 0 0 0 0 1 -1 "
    "0 0 0 0 0 0 872304 8552 0 0 0 0 0 0 84 1 0 0 0 0 0 0 130549825929218 34208 65537 0 0 61440 ";
    DoStridedSliceV2TilingCase(xShape, beginShape, endShape, axisShape, stridesShape, yShape, ConstTensors, expectStr);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_neg_002)
{
    gert::StorageShape xShape = {{102, 102, 102}, {102, 102, 102}};
    gert::StorageShape beginShape = {{3}, {3}};
    gert::StorageShape endShape = {{3}, {3}};
    gert::StorageShape axisShape = {{3}, {3}};
    gert::StorageShape stridesShape = {{3}, {3}};
    gert::StorageShape yShape = {{102, 102, 101}, {102, 102, 101}};

    int32_t begin[3] = {0, 0, 102};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> ConstTensors;
    SetConstInput(1, ge::DT_INT32, begin, 2, ConstTensors);
    int32_t end[3] = {102, 102, 0};
    SetConstInput(2, ge::DT_INT32, end, 2, ConstTensors);
    int32_t axis[3] = {0, 1, 2};
    SetConstInput(3, ge::DT_INT32, axis, 2, ConstTensors);
    int32_t strides[3] = {1, 1, -1};
    SetConstInput(4, ge::DT_INT32, strides, 2, ConstTensors);

    std::string expectStr = "16582 16542 16582 16582 71219147956224 71047349010432 65600 1061208 "
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1061208 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 ";
    DoStridedSliceV2TilingCase(xShape, beginShape, endShape, axisShape, stridesShape, yShape, ConstTensors, expectStr);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_neg_003)
{
    gert::StorageShape xShape = {{102, 102, 102}, {102, 102, 102}};
    gert::StorageShape beginShape = {{3}, {3}};
    gert::StorageShape endShape = {{3}, {3}};
    gert::StorageShape axisShape = {{3}, {3}};
    gert::StorageShape stridesShape = {{3}, {3}};
    gert::StorageShape yShape = {{1, 1, 1}, {1, 1, 1}};

    int32_t begin[3] = {0, 0, 101};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> ConstTensors;
    SetConstInput(1, ge::DT_INT32, begin, 3, ConstTensors);
    int32_t end[3] = {1, 1, 100};
    SetConstInput(2, ge::DT_INT32, end, 3, ConstTensors);
    int32_t axis[3] = {0, 1, 2};
    SetConstInput(3, ge::DT_INT32, axis, 3, ConstTensors);
    int32_t strides[3] = {1, 1, -1};
    SetConstInput(4, ge::DT_INT32, strides, 3, ConstTensors);

    std::string expectStr = "1 0 10404 1 4295221248 0 196609 1 1 1 0 0 0 0 0 0 0 101 0 0 0 0 0 1 1 1 0 0 0 0 0 "
    "1061208 10404 102 0 0 0 0 0 1 1 1 0 0 0 0 0 1 0 0 0 1 1 1 0 0 10404 102 1 0 0 1 1 1 ";
    DoStridedSliceV2TilingCase(xShape, beginShape, endShape, axisShape, stridesShape, yShape, ConstTensors, expectStr);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_neg_004)
{
    gert::StorageShape xShape = {{7, 45506, 2}, {7, 45506, 2}};
    gert::StorageShape beginShape = {{1}, {1}};
    gert::StorageShape endShape = {{1}, {1}};
    gert::StorageShape axisShape = {{1}, {1}};
    gert::StorageShape stridesShape = {{1}, {1}};
    gert::StorageShape yShape = {{7, 45506, 1}, {7, 45506, 1}};

    int32_t begin[1] = {2};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> ConstTensors;
    SetConstInput(1, ge::DT_INT32, begin, 1, ConstTensors);
    int32_t end[1] = {0};
    SetConstInput(2, ge::DT_INT32, end, 1, ConstTensors);
    int32_t axis[1] = {2};
    SetConstInput(3, ge::DT_INT32, axis, 1, ConstTensors);
    int32_t strides[1] = {-2};
    SetConstInput(4, ge::DT_INT32, strides, 1, ConstTensors);

    std::string expectStr = "4978 4928 9956 4978 21380347453440 21165598834688 131136 318542 1 "
    "0 0 0 0 0 0 0 1 0 0 0 0 0 0 1 1 0 0 0 0 0 0 637084 2 0 0 0 0 0 0 318542 1 0 0 0 0 0 0 4978 0 0 0 0 4978 1 0 0 0 2 1 0 0 0 1 1 ";
    DoStridedSliceV2TilingCase(xShape, beginShape, endShape, axisShape, stridesShape, yShape, ConstTensors, expectStr);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_negative_stride)
{
    fe::PlatFormInfos platformInfo;
    InitPlatForm(platformInfo, "Ascend910_9589");

    gert::StorageShape xShape = {{3, 256}, {3, 256}};
    gert::StorageShape beginShape = {{2}, {2}};
    gert::StorageShape endShape = {{2}, {2}};
    gert::StorageShape stridesShape = {{2}, {2}};
    gert::StorageShape yShape = {{3}, {358092}};

    int32_t begin[2] = {0, 256};
    std::vector<std::pair<size_t, std::unique_ptr<uint8_t[]>>> ConstTensors;
    SetConstInput(1, ge::DT_INT32, begin, 2, ConstTensors);
    int32_t end[2] = {3, 0};
    SetConstInput(2, ge::DT_INT32, end, 2, ConstTensors);
    int32_t strides[2] = {3, -1};
    SetConstInput(3, ge::DT_INT32, strides, 2, ConstTensors);

    // compile info
    optiling::StridedSliceV2CompileInfo compileInfo;
    compileInfo.isAscendc = true;
    compileInfo.blockDim = 64;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    compileInfo.cacheLineSize = 256;
    std::string opType("StridedSliceV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str()), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(opType.c_str())->tiling;

    // tilingFunc simulate
    auto param = gert::TilingData::CreateCap(4096);
    auto workspaceSizeHoler = gert::ContinuousVector::Create<size_t>(4096);
    auto workspaceSize = reinterpret_cast<gert::ContinuousVector*>(workspaceSizeHoler.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .NodeIoNum(4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes({&xShape, &beginShape, &endShape, &stridesShape})
                      .OutputShapes({&yShape})
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"begin_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"end_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"ellipsis_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"new_axis_mask", ge::AnyValue::CreateFrom<int64_t>(0)},
                                  {"shrink_axis_mask", ge::AnyValue::CreateFrom<int64_t>(0)}})
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .ConstInput(ConstTensors)
                      .TilingData(param.get())
                      .Workspace(workspaceSize)
                      .Build();

    gert::TilingContext* tilingContext = holder.GetContext<gert::TilingContext>();

    //   workspaces nullptr return failed
    EXPECT_EQ(tilingFunc(tilingContext), ge::GRAPH_SUCCESS);
}

TEST_F(StridedSliceV2TilingTest, StridedSliceV2Tiling_parsetiling_test) {
    string compile_info_string = R"({
        "_pattern":"ElemWise", 
        "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                        "Intrinsic_fix_pipe_l0c2out": false,
                        "Intrinsic_data_move_l12ub": true,
                        "Intrinsic_data_move_l0c2ub": true,
                        "Intrinsic_data_move_out2l1_nd2nz": false,
                        "UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                        "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                        "CORE_NUM": 64, "socVersion": "Ascend910_95"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);

    //platform info
    fe::PlatFormInfos platform_info;
    platform_info.Init();

    // compile info
    optiling::StridedSliceV2CompileInfo compile_info;

    string op_type("StridedSliceV2");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;

    // tilingParseFunc simulate
    compile_info_string = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                        .KernelIONum(2, 1)
                        .Inputs({const_cast<char *>(compile_info_string.c_str()), reinterpret_cast<void *>(&platform_info)})
                        .Outputs({&compile_info})
                        .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
}