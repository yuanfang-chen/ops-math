/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conversion/batch_to_space_nd/op_kernel/arch35/batch_to_space_nd_tiling_data.h"
#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using ::testing::Contains;
using ::testing::ElementsAreArray;
using ::testing::Not;

class BatchToSpaceNDTilingSmallCTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        GTEST_SKIP() << "Temporarily skip the entire test class until the SmallC template is reopened.";
        std::cout << "BatchToSpaceNDTilingSmallCTest SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "BatchToSpaceNDTilingSmallCTest TearDown" << std::endl;
    }

    template <typename T>
    inline T AlignBlockSize(T size)
    {
        return (size + 31) / 32 * 32;
    }

    std::vector<uint64_t> Shape2Vec(uint64_t shape[], size_t size)
    {
        return std::vector<uint64_t>(shape, shape + size);
    }

    void CheckBuffSize(B2SNDSmallCTilingData* data, uint32_t blockShapeDimNum, ge::DataType dataType)
    {
        int dSize = ge::GetSizeByDataType(dataType);
        uint32_t rank = blockShapeDimNum + blockShapeDimNum + 2;

        size_t yAxisPerm[MAX_EXPAND_RANK]{};
        // batch
        yAxisPerm[0] = blockShapeDimNum;
        // remain
        yAxisPerm[rank - 1] = rank - 1;
        for (size_t i = 0; i < blockShapeDimNum; ++i) {
            // block shape
            yAxisPerm[2 + i * 2] = i;
            // space
            yAxisPerm[1 + i * 2] = blockShapeDimNum + 1 + i;
        }
        size_t xAxisToYAxis[MAX_EXPAND_RANK]{};
        for (size_t i = 0; i < rank; ++i) {
            xAxisToYAxis[yAxisPerm[i]] = i;
        }

        std::set<size_t> xInner{};
        std::set<size_t> xOutter{};
        std::set<size_t> yInner{};
        std::set<size_t> yOutter{};
        for (size_t i = data->inUbAxis + 1; i < rank; ++i) {
            xInner.insert(i);
        }
        for (size_t i = xAxisToYAxis[data->outUbAxis] + 1; i < rank; ++i) {
            yInner.insert(yAxisPerm[i]);
        }
        std::set_difference(
            yInner.begin(), yInner.end(), xInner.begin(), xInner.end(), std::inserter(xOutter, xOutter.begin()));
        std::set_difference(
            xInner.begin(), xInner.end(), yInner.begin(), yInner.end(), std::inserter(yOutter, yOutter.begin()));

        // 切同一根轴，则切的大小要相等
        if (data->inUbAxis == data->outUbAxis) {
            EXPECT_EQ(data->inUbFactor, data->outUbFactor);
        } else {
            // 检查切分轴不是另一侧的内轴
            // 切分轴是0轴，且满切的情况除外
            if (!(xAxisToYAxis[data->outUbAxis] == 0 && data->outUbFactor == data->croppedInShape[data->outUbAxis])) {
                EXPECT_THAT(xInner, Not(Contains(data->outUbAxis)));
            }
            if (!(data->inUbAxis == 0 && data->inUbFactor == data->croppedInShape[data->inUbAxis])) {
                EXPECT_THAT(yInner, Not(Contains(data->inUbAxis)));
            }
        }

        // 计算输入需要bufsize
        // UB内轴
        uint64_t xNeedBufSize = data->inUbFactor;
        for (auto i : xInner) {
            xNeedBufSize *= data->croppedInShape[i];
        }
        xNeedBufSize = AlignBlockSize(xNeedBufSize);
        // UB外轴
        xNeedBufSize *= (data->inUbAxis == data->outUbAxis) ? 1 : data->outUbFactor;
        for (auto i : xOutter) {
            xNeedBufSize *= data->croppedInShape[i];
        }
        EXPECT_GE(data->ubTileSize, xNeedBufSize);
        // 计算输出需要bufsize
        // UB内轴
        uint64_t yNeedBufSize = data->outUbFactor;
        for (auto i : yInner) {
            yNeedBufSize *= data->croppedInShape[i];
        }
        yNeedBufSize = AlignBlockSize(yNeedBufSize);
        // UB外轴
        yNeedBufSize *= (data->inUbAxis == data->outUbAxis) ? 1 : data->inUbFactor;
        for (auto i : yOutter) {
            yNeedBufSize *= data->croppedInShape[i];
        }
        EXPECT_GE(data->ubTileSize, yNeedBufSize);
    }
};

namespace {
B2SNDCompileInfo compileInfo;
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_precrop_nocrop)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {1, 1, 1, 2};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{30, 3, 5, 4}, {30, 3, 5, 4}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{5, 4, 12, 4}, {5, 4, 12, 4}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({2, 3, 5, 3, 5, 4}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({2, 3, 5, 3, 5, 4}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_precrop_cropspace)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {1, 3, 4, 6};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{30, 3, 5, 4}, {30, 3, 5, 4}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{5, 2, 5, 4}, {5, 2, 5, 4}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({2, 3, 5, 3, 5, 4}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({2, 3, 5, 2, 2, 4}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_precrop_cropblockshape)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {1, 4, 9, 4};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{30, 3, 5, 4}, {30, 3, 5, 4}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{5, 1, 2, 4}, {5, 1, 2, 4}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({2, 3, 5, 3, 5, 4}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({1, 2, 5, 1, 1, 4}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_fullload)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{30, 3, 5, 4}, {30, 3, 5, 4}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{5, 6, 15, 4}, {5, 6, 15, 4}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({2, 3, 5, 3, 5, 4}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({2, 3, 5, 3, 5, 4}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
    EXPECT_EQ(data->coreNum, 1);
    EXPECT_EQ(data->inUbAxis, 0);
    EXPECT_EQ(data->outUbAxis, 2);
    EXPECT_EQ(data->inUbFactor, 2);
    EXPECT_EQ(data->outUbFactor, 5);
    EXPECT_EQ(data->ubTotalCount, 1);
    EXPECT_EQ(data->ubPerCount, 1);
    EXPECT_EQ(tilingInfo.blockNum, 1);
    CheckBuffSize(data, blockShapeValues.size(), dataType);
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_cut_common)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{30, 300, 5000, 4}, {30, 300, 5000, 4}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{5, 600, 15000, 4}, {5, 600, 15000, 4}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({2, 3, 5, 300, 5000, 4}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({2, 3, 5, 300, 5000, 4}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
    EXPECT_EQ(data->coreNum, 64);
    EXPECT_EQ(data->inUbAxis, 4);
    EXPECT_EQ(data->outUbAxis, 4);
    EXPECT_EQ(data->inUbFactor, 1364);
    EXPECT_EQ(data->outUbFactor, 1364);
    EXPECT_EQ(data->ubTotalCount, 12000);
    EXPECT_EQ(data->ubPerCount, 188);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    CheckBuffSize(data, blockShapeValues.size(), dataType);
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_cut_diff)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{30, 300, 300, 4}, {30, 300, 300, 4}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{5, 600, 900, 4}, {5, 600, 900, 4}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({2, 3, 5, 300, 300, 4}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({2, 3, 5, 300, 300, 4}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
    EXPECT_EQ(data->coreNum, 63);
    EXPECT_EQ(data->inUbAxis, 3);
    EXPECT_EQ(data->outUbAxis, 0);
    EXPECT_EQ(data->inUbFactor, 3);
    EXPECT_EQ(data->outUbFactor, 1);
    EXPECT_EQ(data->ubTotalCount, 1000);
    EXPECT_EQ(data->ubPerCount, 16);
    EXPECT_EQ(tilingInfo.blockNum, 63);
    CheckBuffSize(data, blockShapeValues.size(), dataType);
}

TEST_F(BatchToSpaceNDTilingSmallCTest, BatchToSpaceNDTilingSmallCTest_cut_n)
{
    auto dataType = ge::DT_FLOAT;
    std::vector<int32_t> blockShapeValues = {3, 5};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};
    gert::TilingContextPara tilingContextPara(
        "BatchToSpaceND",
        {
            {{{855, 85, 1, 6}, {855, 85, 1, 6}}, dataType, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{57, 255, 5, 6}, {57, 255, 5, 6}}, dataType, ge::FORMAT_ND},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    auto tilingRet = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(tilingRet);
    std::vector<int64_t> expectWorkspaces = {0};
    EXPECT_EQ(tilingInfo.workspaceSizes, expectWorkspaces);
    EXPECT_EQ(tilingInfo.tilingKey, 0b0'00000010'00000010);
    ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(B2SNDSmallCTilingData));
    B2SNDSmallCTilingData* data = reinterpret_cast<B2SNDSmallCTilingData*>(tilingInfo.tilingData.get());
    EXPECT_THAT(Shape2Vec(data->oriInShape, 6), ElementsAreArray({3, 5, 57, 85, 1, 6}));
    EXPECT_THAT(Shape2Vec(data->croppedInShape, 6), ElementsAreArray({3, 5, 57, 85, 1, 6}));
    EXPECT_THAT(Shape2Vec(*data->crops, 4), ElementsAreArray(cropsValues));
    EXPECT_EQ(data->coreNum, 29);
    EXPECT_EQ(data->inUbAxis, 2);
    EXPECT_EQ(data->outUbAxis, 2);
    EXPECT_EQ(data->inUbFactor, 2);
    EXPECT_EQ(data->outUbFactor, 2);
    EXPECT_EQ(data->ubTotalCount, 29);
    EXPECT_EQ(data->ubPerCount, 1);
    EXPECT_EQ(tilingInfo.blockNum, 29);
    CheckBuffSize(data, blockShapeValues.size(), dataType);
}
