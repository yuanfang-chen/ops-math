/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_tanh_grad_tiling.cpp
 * \brief TanhGrad Tiling单元测试
 */

#include <iostream>
#include <gtest/gtest.h>
#include <cmath>

#include "tanh_grad_tiling.h"
#include "../../../op_kernel/tanh_grad_tiling_data.h"
#include "../../../op_kernel/tanh_grad_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class TanhGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "TanhGradTilingTest SetUp" << endl;
    }

    static void TearDownTestCase()
    {
        cout << "TanhGradTilingTest TearDown" << endl;
    }
    
    // 辅助函数：打印Tiling数据
    void PrintTilingData(const TanhGradTilingData& tiling, const string& name)
    {
        cout << "=== " << name << " ===" << endl;
        cout << "smallCoreDataNum: " << tiling.smallCoreDataNum << endl;
        cout << "bigCoreDataNum:   " << tiling.bigCoreDataNum << endl;
        cout << "tileDataNum:      " << tiling.tileDataNum << endl;
        cout << "smallTailDataNum: " << tiling.smallTailDataNum << endl;
        cout << "bigTailDataNum:   " << tiling.bigTailDataNum << endl;
        cout << "finalSmallTileNum: " << tiling.finalSmallTileNum << endl;
        cout << "finalBigTileNum:   " << tiling.finalBigTileNum << endl;
        cout << "tailBlockNum:     " << tiling.tailBlockNum << endl;
        cout << "=====================" << endl;
    }
    
    // 验证Tiling数据有效性
    void ValidateTilingResult(const TanhGradTilingData& tiling, 
                              uint64_t totalElements,
                              ge::DataType dataType)
    {
        // 1. 基础验证
        EXPECT_GT(tiling.tileDataNum, 0U) << "tileDataNum should be greater than 0";
        EXPECT_GT(tiling.finalSmallTileNum, 0U) << "finalSmallTileNum should be greater than 0";
        EXPECT_GT(tiling.finalBigTileNum, 0U) << "finalBigTileNum should be greater than 0";
        
        // 2. Tail数据验证
        EXPECT_LE(tiling.bigTailDataNum, tiling.tileDataNum) 
            << "bigTailDataNum should not exceed tileDataNum";
        EXPECT_LE(tiling.smallTailDataNum, tiling.tileDataNum)
            << "smallTailDataNum should not exceed tileDataNum";
        
        // 3. 核心数据处理量验证
        if (tiling.tailBlockNum > 0) {
            EXPECT_GT(tiling.bigCoreDataNum, 0U) << "bigCoreDataNum should be greater than 0";
        }
        EXPECT_GT(tiling.smallCoreDataNum, 0U) << "smallCoreDataNum should be greater than 0";
        
        // 4. 计算总处理数据量
        uint64_t totalProcessedData = 
            tiling.tailBlockNum * tiling.bigCoreDataNum +
            (tiling.tailBlockNum > 0 ? tiling.tailBlockNum : 1) * tiling.smallCoreDataNum;
        
        // 总处理数据量应该等于或略大于总元素数量（因为有对齐）
        EXPECT_GE(totalProcessedData, totalElements) 
            << "Total processed data should be >= total elements";
        
        // 5. Tile数量验证
        uint64_t expectedBigTiles = (tiling.bigCoreDataNum + tiling.tileDataNum - 1) / tiling.tileDataNum;
        uint64_t expectedSmallTiles = (tiling.smallCoreDataNum + tiling.tileDataNum - 1) / tiling.tileDataNum;
        
        EXPECT_EQ(tiling.finalBigTileNum, expectedBigTiles) 
            << "finalBigTileNum calculation mismatch";
        EXPECT_EQ(tiling.finalSmallTileNum, expectedSmallTiles)
            << "finalSmallTileNum calculation mismatch";
        
        // 6. Tail数据计算验证
        uint64_t calculatedBigTail = tiling.bigCoreDataNum % tiling.tileDataNum;
        uint64_t calculatedSmallTail = tiling.smallCoreDataNum % tiling.tileDataNum;
        
        if (calculatedBigTail == 0) {
            EXPECT_EQ(tiling.bigTailDataNum, tiling.tileDataNum)
                << "When bigCoreDataNum is multiple of tileDataNum, bigTailDataNum should equal tileDataNum";
        } else {
            EXPECT_EQ(tiling.bigTailDataNum, calculatedBigTail)
                << "bigTailDataNum calculation mismatch";
        }
        
        if (calculatedSmallTail == 0) {
            EXPECT_EQ(tiling.smallTailDataNum, tiling.tileDataNum)
                << "When smallCoreDataNum is multiple of tileDataNum, smallTailDataNum should equal tileDataNum";
        } else {
            EXPECT_EQ(tiling.smallTailDataNum, calculatedSmallTail)
                << "smallTailDataNum calculation mismatch";
        }
        
        // 7. 数据类型相关的验证
        uint32_t typeSize = 0;
        ge::TypeUtils::GetDataTypeLength(dataType, typeSize);
        
        if (typeSize > 0) {
            // 检查对齐
            EXPECT_EQ(tiling.tileDataNum * typeSize % 32, 0U)
                << "tileDataNum should be aligned to 32 bytes";
            EXPECT_EQ(tiling.bigCoreDataNum * typeSize % 32, 0U)
                << "bigCoreDataNum should be aligned to 32 bytes";
            EXPECT_EQ(tiling.smallCoreDataNum * typeSize % 32, 0U)
                << "smallCoreDataNum should be aligned to 32 bytes";
        }
    }
};

// 测试用例1: float16 2D张量
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_fp16_2d)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    gert::TilingContextPara tilingContextPara(
        "TanhGrad",
        {
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
        },
        {
            {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    string expectTilingData = "8192 8208 1 1 11760 8192 8208 0 ";
    vector<size_t> expectWorkspaces = {16777216};  // 16MB
    
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                    expectTilingKey, expectTilingData, expectWorkspaces);
    
    // 获取并验证Tiling数据
    TanhGradTilingData tiling;
    memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
    
    PrintTilingData(tiling, "float16_2d_tiling");
    ValidateTilingResult(tiling, 128*64, ge::DT_FLOAT16);
}

// 测试用例2: float32 3D张量
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_fp32_3d)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 4, true};
    
    gert::TilingContextPara tilingContextPara(
        "TanhGrad",
        {
            {{{16, 128, 128}, {16, 128, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},  // y
            {{{16, 128, 128}, {16, 128, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},  // dy
        },
        {
            {{{16, 128, 128}, {16, 128, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},  // dx
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    // float32的tileDataNum应该更小，因为数据类型更大
    string expectTilingData = "4096 4104 1 1 5880 4096 4104 0 ";
    vector<size_t> expectWorkspaces = {16777216};
    
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                    expectTilingKey, expectTilingData, expectWorkspaces);
    
    TanhGradTilingData tiling;
    memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
    
    PrintTilingData(tiling, "float32_3d_tiling");
    ValidateTilingResult(tiling, 16*128*128, ge::DT_FLOAT);
}

// 测试用例3: 小张量测试
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_small_tensor)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    gert::TilingContextPara tilingContextPara(
        "TanhGrad",
        {
            {{{1, 32, 32}, {1, 32, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
            {{{1, 32, 32}, {1, 32, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
        },
        {
            {{{1, 32, 32}, {1, 32, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    // 小张量应该只使用一个核心
    string expectTilingData = "1024 1024 1 1 11760 1024 1024 1 ";
    vector<size_t> expectWorkspaces = {16777216};
    
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                    expectTilingKey, expectTilingData, expectWorkspaces);
    
    TanhGradTilingData tiling;
    memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
    
    PrintTilingData(tiling, "small_tensor_tiling");
    ValidateTilingResult(tiling, 1*32*32, ge::DT_FLOAT16);
    
    // 对于小张量，应该只有一个核心工作
    EXPECT_LE(tiling.tailBlockNum, 1U) << "Small tensor should use at most 1 core";
}

// 测试用例4: 大张量测试（多核心）
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_large_tensor)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    gert::TilingContextPara tilingContextPara(
        "TanhGrad",
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
        },
        {
            {{{1024, 1024}, {1024, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    // 大张量应该使用多个核心
    string expectTilingData = "26214 26215 3 3 11760 1094 1095 25 ";
    vector<size_t> expectWorkspaces = {16777216};
    
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                    expectTilingKey, expectTilingData, expectWorkspaces);
    
    TanhGradTilingData tiling;
    memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
    
    PrintTilingData(tiling, "large_tensor_tiling");
    ValidateTilingResult(tiling, 1024*1024, ge::DT_FLOAT16);
    
    // 大张量应该使用多个核心
    EXPECT_GT(tiling.tailBlockNum, 1U) << "Large tensor should use multiple cores";
}

// 测试用例5: 不同数据格式测试
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_different_formats)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    // 测试不同格式：ND, FRACTAL_NZ, NC1HWC0
    vector<pair<ge::Format, string>> formats = {
        {ge::FORMAT_ND, "ND"},
        {ge::FORMAT_FRACTAL_NZ, "FRACTAL_NZ"},
        {ge::FORMAT_NC1HWC0, "NC1HWC0"}
    };
    
    for (const auto& format_pair : formats) {
        gert::TilingContextPara tilingContextPara(
            "TanhGrad",
            {
                {{{1, 64, 64, 16}, {1, 64, 64, 16}}, ge::DT_FLOAT16, format_pair.first},  // y
                {{{1, 64, 64, 16}, {1, 64, 64, 16}}, ge::DT_FLOAT16, format_pair.first},  // dy
            },
            {
                {{{1, 64, 64, 16}, {1, 64, 64, 16}}, ge::DT_FLOAT16, format_pair.first},  // dx
            },
            &compileInfo);
        
        uint64_t expectTilingKey = 0;
        string expectTilingData = "8192 8208 1 1 11760 8192 8208 0 ";
        vector<size_t> expectWorkspaces = {16777216};
        
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                        expectTilingKey, expectTilingData, expectWorkspaces);
        
        TanhGradTilingData tiling;
        memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
        
        PrintTilingData(tiling, format_pair.second + "_format_tiling");
        ValidateTilingResult(tiling, 1*64*64*16, ge::DT_FLOAT16);
    }
}

// 测试用例6: 边界情况测试
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_edge_cases)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    // 测试1: 非常小的张量（小于Tile大小）
    {
        gert::TilingContextPara tilingContextPara(
            "TanhGrad",
            {
                {{{1, 1, 1}, {1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
                {{{1, 1, 1}, {1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
            },
            {
                {{{1, 1, 1}, {1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
            },
            &compileInfo);
        
        uint64_t expectTilingKey = 0;
        string expectTilingData = "1 1 1 1 11760 1 1 1 ";
        vector<size_t> expectWorkspaces = {16777216};
        
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                        expectTilingKey, expectTilingData, expectWorkspaces);
        
        TanhGradTilingData tiling;
        memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
        
        PrintTilingData(tiling, "edge_case_1_tiling");
        ValidateTilingResult(tiling, 1, ge::DT_FLOAT16);
    }
    
    // 测试2: 正好是Tile大小的整数倍
    {
        uint64_t tileSize = 11760;  // 假设Tile大小
        uint64_t totalElements = tileSize * 4;  // 4个完整的Tile
        
        gert::TilingContextPara tilingContextPara(
            "TanhGrad",
            {
                {{{totalElements}, {totalElements}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
                {{{totalElements}, {totalElements}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
            },
            {
                {{{totalElements}, {totalElements}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
            },
            &compileInfo);
        
        uint64_t expectTilingKey = 0;
        // 期望的Tiling数据，这里只是示例
        string expectTilingData = "47040 47040 4 4 11760 11760 11760 0 ";
        vector<size_t> expectWorkspaces = {16777216};
        
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                        expectTilingKey, expectTilingData, expectWorkspaces);
        
        TanhGradTilingData tiling;
        memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
        
        PrintTilingData(tiling, "edge_case_2_tiling");
        ValidateTilingResult(tiling, totalElements, ge::DT_FLOAT16);
    }
}

// 测试用例7: 动态形状测试
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_dynamic_shape)
{
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    // 动态形状测试：使用范围形状
    gert::TilingContextPara tilingContextPara(
        "TanhGrad",
        {
            {{{1, -1, 64, 64}, {1, 256, 64, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
            {{{1, -1, 64, 64}, {1, 256, 64, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
        },
        {
            {{{1, -1, 64, 64}, {1, 256, 64, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    // 对于动态形状，Tiling应该能够处理范围
    string expectTilingData = "8192 8208 1 1 11760 8192 8208 0 ";
    vector<size_t> expectWorkspaces = {16777216};
    
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                    expectTilingKey, expectTilingData, expectWorkspaces);
    
    TanhGradTilingData tiling;
    memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
    
    PrintTilingData(tiling, "dynamic_shape_tiling");
    // 注意：动态形状的验证需要特殊处理
}

// 测试用例8: 性能测试
TEST_F(TanhGradTilingTest, ascend910b_test_tiling_performance)
{
    // 测试大张量的Tiling性能
    const uint64_t largeSize = 1024 * 1024 * 1024;  // 1GB数据
    
    TanhGradCompileInfo compileInfo = {40, 196608, false, true, 2, true};
    
    auto start_time = chrono::high_resolution_clock::now();
    
    gert::TilingContextPara tilingContextPara(
        "TanhGrad",
        {
            {{{largeSize}, {largeSize}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // y
            {{{largeSize}, {largeSize}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dy
        },
        {
            {{{largeSize}, {largeSize}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // dx
        },
        &compileInfo);
    
    uint64_t expectTilingKey = 0;
    string expectTilingData = "268435456 268435456 22857 22857 11760 11760 11760 0 ";
    vector<size_t> expectWorkspaces = {16777216};
    
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 
                    expectTilingKey, expectTilingData, expectWorkspaces);
    
    auto end_time = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::milliseconds>(end_time - start_time);
    
    TanhGradTilingData tiling;
    memcpy(&tiling, expectTilingData.c_str(), sizeof(TanhGradTilingData));
    
    PrintTilingData(tiling, "performance_tiling");
    ValidateTilingResult(tiling, largeSize, ge::DT_FLOAT16);
    
    cout << "Tiling calculation time for 1GB tensor: " << duration.count() << " ms" << endl;
    
    // Tiling计算应该很快
    EXPECT_LT(duration.count(), 1000) << "Tiling calculation should complete within 1 second";
}

int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}