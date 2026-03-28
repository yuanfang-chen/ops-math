/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
* 我们正常的版权申明，下面是我们的备注
*
* NOTE: Portions of this code were AI-generated and have been
* technically reviewed for functional accuracy and security
*/

/*!
 * \file test_cdist_grad_tiling.cpp
 * \brief CdistGrad Tiling UT - Iteration 1, 2 & 3
 *
 * Iteration 1: p=2 (P_MODE=1) + fp32 core path
 * - UT-T-001: Basic tiling parameter computation
 * - UT-T-005: Multi-core split verification
 * - UT-T-007: M non-aligned case
 *
 * Iteration 2: All 4 P_MODE branches + R chunking + 2D input
 * - UT-T-002: p=1 branch selection (P_MODE=0)
 * - UT-T-003: p=inf branch selection (P_MODE=2)
 * - UT-T-004: General p branch selection (P_MODE=3)
 * - UT-T-006: R chunking (large R triggers rTile < R)
 * - 2D input: 2D shape treated as B=1 in Tiling
 *
 * Iteration 3: fp16 dtype support
 * - UT-T-008: fp16 basic tiling (B=2,P=4,R=3,M=5,fp16,p=2)
 * - fp16 + p=1 branch selection
 * - fp16 + large R chunking (cast buffer reduces available UB)
 */

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include "tiling_case_executor.h"
#include "cdist_grad_tiling_data.h"

using namespace std;
using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

// CompileInfo placeholder required by TilingContextBuilder::Build()
struct CdistGradCompileInfo {};
static CdistGradCompileInfo g_compileInfo;

// Helper: Create a TilingContextPara for CdistGrad
// Inputs:
//   0: grad_output (B, P, R) or (P, R)
//   1: x1 (B, P, M) or (P, M)
//   2: x2 (B, R, M) or (R, M)
//   3: cdist_result (B, P, R) or (P, R)
// Attr: p (float)
// Output: grad_x1 (B, P, M) or (P, M)
static gert::TilingContextPara MakeCdistGradPara3D(
    int64_t B, int64_t P, int64_t R, int64_t M,
    float pValue,
    ge::DataType dtype = ge::DT_FLOAT)
{
    gert::StorageShape gradOutputShape({B, P, R}, {B, P, R});
    gert::StorageShape x1Shape({B, P, M}, {B, P, M});
    gert::StorageShape x2Shape({B, R, M}, {B, R, M});
    gert::StorageShape cdistResultShape({B, P, R}, {B, P, R});
    gert::StorageShape outputShape({B, P, M}, {B, P, M});

    std::vector<OpAttr> attrs = {
        OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(pValue)),
    };

    std::vector<TensorDesc> inputs = {
        TensorDesc(gradOutputShape, dtype, ge::FORMAT_ND),
        TensorDesc(x1Shape, dtype, ge::FORMAT_ND),
        TensorDesc(x2Shape, dtype, ge::FORMAT_ND),
        TensorDesc(cdistResultShape, dtype, ge::FORMAT_ND),
    };
    std::vector<TensorDesc> outputs = {
        TensorDesc(outputShape, dtype, ge::FORMAT_ND),
    };

    return gert::TilingContextPara("CdistGrad", inputs, outputs, attrs, &g_compileInfo);
}

// Helper: Run tiling and extract CdistGradTilingData
static bool RunTilingAndGetData(const gert::TilingContextPara& para,
                                TilingInfo& info,
                                CdistGradTilingData& td)
{
    bool ok = ExecuteTiling(para, info);
    if (!ok) return false;
    if (info.tilingDataSize < sizeof(CdistGradTilingData)) return false;
    memcpy(&td, info.tilingData.get(), sizeof(CdistGradTilingData));
    return true;
}

// ============================================================================
// Iteration 1: p=2 + fp32 core path
// ============================================================================

// UT-T-001: p=2 basic tiling
// B=2, P=4, R=3, M=5, fp32, p=2
// Expected: P_MODE=1, mAligned=8 (5*4=20 bytes, aligned to 32=8 floats), rTile=3
TEST(CdistGradTiling, P2_BasicTiling)
{
    auto para = MakeCdistGradPara3D(2, 4, 3, 5, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape parameters
    EXPECT_EQ(td.batchSize, 2);
    EXPECT_EQ(td.pSize, 4);
    EXPECT_EQ(td.rSize, 3);
    EXPECT_EQ(td.mSize, 5);

    // p mode: p=2 => P_MODE=1
    EXPECT_EQ(td.pModeInt, 1);
    EXPECT_DOUBLE_EQ(td.pValue, 2.0);

    // M alignment: M=5, sizeof(float)=4, 5*4=20, aligned to 32 => 8 floats
    EXPECT_EQ(td.mAligned, 8);

    // R tile: small R, should fit entirely
    EXPECT_EQ(td.rTile, 3);
    EXPECT_EQ(td.numRChunks, 1);
    EXPECT_EQ(td.lastRChunkSize, 3);

    // Multi-core: totalTasks = B*P = 8
    EXPECT_GT(td.usedCoreNum, 0);
    EXPECT_GT(td.tasksPerCore, 0);
    EXPECT_GT(td.tailCoreTasks, 0);

    // Buffer parameters
    EXPECT_GT(td.rTileAligned, 0);
    EXPECT_GE(td.maskBufSize, 32);
    EXPECT_GE(td.tmpReduceBufSize, 4096);

    // blockDim should match usedCoreNum
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// UT-T-005: Multi-core split
// B=4, P=100, R=10, M=16, fp32, p=2
// totalTasks = 400, should use multiple cores
TEST(CdistGradTiling, P2_MultiCoreSplit)
{
    auto para = MakeCdistGradPara3D(4, 100, 10, 16, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 4);
    EXPECT_EQ(td.pSize, 100);
    EXPECT_EQ(td.rSize, 10);
    EXPECT_EQ(td.mSize, 16);

    // Multi-core: totalTasks = 400, with default 64 cores should use multiple
    EXPECT_GT(td.usedCoreNum, 1);
    EXPECT_GT(td.tasksPerCore, 0);
    EXPECT_GT(td.tailCoreTasks, 0);

    // Verify multi-core consistency: (usedCoreNum-1)*tasksPerCore + tailCoreTasks = totalTasks
    int64_t totalTasks = td.batchSize * td.pSize;
    EXPECT_EQ((td.usedCoreNum - 1) * td.tasksPerCore + td.tailCoreTasks, totalTasks);

    // blockDim
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);

    // p mode
    EXPECT_EQ(td.pModeInt, 1);

    // R should fit in one chunk for small R
    EXPECT_EQ(td.rTile, 10);
    EXPECT_EQ(td.numRChunks, 1);
}

// UT-T-007: M non-aligned
// B=1, P=2, R=2, M=3, fp32, p=2
// M=3, sizeof(float)=4, 3*4=12 bytes, aligned to 32 => 8 floats
TEST(CdistGradTiling, P2_MNonAligned)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 3, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 2);
    EXPECT_EQ(td.mSize, 3);

    // M alignment: M=3, 3*4=12 => aligned to 32 bytes => 8 floats
    EXPECT_EQ(td.mAligned, 8);

    // p mode
    EXPECT_EQ(td.pModeInt, 1);

    // R tile: small R fits entirely
    EXPECT_EQ(td.rTile, 2);
    EXPECT_EQ(td.numRChunks, 1);
}

// Additional: M already aligned (M=8)
// B=1, P=2, R=2, M=8, fp32, p=2
// M=8, sizeof(float)=4, 8*4=32 bytes, already aligned => 8 floats
TEST(CdistGradTiling, P2_MAligned)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 8, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.mSize, 8);
    EXPECT_EQ(td.mAligned, 8);
    EXPECT_EQ(td.pModeInt, 1);
    EXPECT_EQ(td.rTile, 2);
}

// Additional: Verify rTileAligned computation
// B=2, P=4, R=3, M=5, p=2
// rTile=3, 3*4=12 bytes, aligned to 32 => 8 floats
TEST(CdistGradTiling, P2_RTileAligned)
{
    auto para = MakeCdistGradPara3D(2, 4, 3, 5, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // rTile=3, 3*4=12 => aligned to 32 => 8 elements
    EXPECT_EQ(td.rTile, 3);
    EXPECT_EQ(td.rTileAligned, 8);
}

// Verify single task scenario (B=1, P=1)
TEST(CdistGradTiling, P2_SingleTask)
{
    auto para = MakeCdistGradPara3D(1, 1, 5, 16, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Only one task: B*P=1
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 1);
    EXPECT_EQ(td.usedCoreNum, 1);
    EXPECT_EQ(td.tasksPerCore, 1);
    EXPECT_EQ(td.tailCoreTasks, 1);
    EXPECT_EQ(info.blockNum, 1u);
}

// Verify larger M (M=64)
TEST(CdistGradTiling, P2_LargerM)
{
    auto para = MakeCdistGradPara3D(2, 4, 10, 64, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.mSize, 64);
    EXPECT_EQ(td.mAligned, 64);  // 64*4=256, already 32-byte aligned
    EXPECT_EQ(td.pModeInt, 1);
    EXPECT_GT(td.rTile, 0);
    EXPECT_LE(td.rTile, 10);
}

// Verify mask buffer and tmpReduce buffer sizes
TEST(CdistGradTiling, P2_BufferSizes)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 5, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // maskBufSize: ceil(mAligned/8) rounded to 32 bytes, minimum 32
    // mAligned=8, 8/8=1, ceil(1,32)*32 = 32
    EXPECT_GE(td.maskBufSize, 32);

    // tmpReduceBufSize: minimum 4096
    EXPECT_GE(td.tmpReduceBufSize, 4096);
}

// ============================================================================
// Iteration 2: All 4 P_MODE branches + R chunking + 2D input
// ============================================================================

// Helper: Create a TilingContextPara for CdistGrad with 2D inputs
// 2D inputs: grad_output (P, R), x1 (P, M), x2 (R, M), cdist_result (P, R)
// Output: grad_x1 (P, M)
static gert::TilingContextPara MakeCdistGradPara2D(
    int64_t P, int64_t R, int64_t M,
    float pValue,
    ge::DataType dtype = ge::DT_FLOAT)
{
    gert::StorageShape gradOutputShape({P, R}, {P, R});
    gert::StorageShape x1Shape({P, M}, {P, M});
    gert::StorageShape x2Shape({R, M}, {R, M});
    gert::StorageShape cdistResultShape({P, R}, {P, R});
    gert::StorageShape outputShape({P, M}, {P, M});

    std::vector<OpAttr> attrs = {
        OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(pValue)),
    };

    std::vector<TensorDesc> inputs = {
        TensorDesc(gradOutputShape, dtype, ge::FORMAT_ND),
        TensorDesc(x1Shape, dtype, ge::FORMAT_ND),
        TensorDesc(x2Shape, dtype, ge::FORMAT_ND),
        TensorDesc(cdistResultShape, dtype, ge::FORMAT_ND),
    };
    std::vector<TensorDesc> outputs = {
        TensorDesc(outputShape, dtype, ge::FORMAT_ND),
    };

    return gert::TilingContextPara("CdistGrad", inputs, outputs, attrs, &g_compileInfo);
}

// --------------------------------------------------------------------------
// UT-T-002: p=1 branch selection
// B=1, P=2, R=2, M=8, fp32, p=1
// Expected: P_MODE=0 (Manhattan distance)
// --------------------------------------------------------------------------
TEST(CdistGradTiling, P1_BranchSelection)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 8, 1.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 2);
    EXPECT_EQ(td.mSize, 8);

    // p mode: p=1 => P_MODE=0
    EXPECT_EQ(td.pModeInt, 0);
    EXPECT_DOUBLE_EQ(td.pValue, 1.0);

    // M alignment: M=8, 8*4=32 bytes, already aligned => 8 floats
    EXPECT_EQ(td.mAligned, 8);

    // R tile: small R fits entirely
    EXPECT_EQ(td.rTile, 2);
    EXPECT_EQ(td.numRChunks, 1);
    EXPECT_EQ(td.lastRChunkSize, 2);

    // blockDim should match usedCoreNum
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// UT-T-003: p=inf branch selection
// B=1, P=2, R=2, M=8, fp32, p=inf
// Expected: P_MODE=2 (Chebyshev distance)
// --------------------------------------------------------------------------
TEST(CdistGradTiling, PInf_BranchSelection)
{
    float pInf = std::numeric_limits<float>::infinity();
    auto para = MakeCdistGradPara3D(1, 2, 2, 8, pInf);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 2);
    EXPECT_EQ(td.mSize, 8);

    // p mode: p=inf => P_MODE=2
    EXPECT_EQ(td.pModeInt, 2);
    EXPECT_TRUE(std::isinf(td.pValue));

    // M alignment
    EXPECT_EQ(td.mAligned, 8);

    // R tile
    EXPECT_EQ(td.rTile, 2);
    EXPECT_EQ(td.numRChunks, 1);

    // blockDim
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// UT-T-004: General p branch selection
// B=1, P=2, R=2, M=8, fp32, p=3
// Expected: P_MODE=3
// --------------------------------------------------------------------------
TEST(CdistGradTiling, PGeneral_BranchSelection)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 8, 3.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 2);
    EXPECT_EQ(td.mSize, 8);

    // p mode: p=3 => P_MODE=3 (general)
    EXPECT_EQ(td.pModeInt, 3);
    EXPECT_DOUBLE_EQ(td.pValue, 3.0);

    // pValueF should also be set
    EXPECT_FLOAT_EQ(td.pValueF, 3.0f);

    // M alignment
    EXPECT_EQ(td.mAligned, 8);

    // R tile
    EXPECT_EQ(td.rTile, 2);
    EXPECT_EQ(td.numRChunks, 1);

    // blockDim
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// UT-T-006: R chunking (large R triggers rTile < R)
// B=1, P=2, R=1000, M=256, fp32, p=2
// Expected: rTile < R, numRChunks > 1
// --------------------------------------------------------------------------
TEST(CdistGradTiling, P2_RChunking)
{
    auto para = MakeCdistGradPara3D(1, 2, 1000, 256, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 1000);
    EXPECT_EQ(td.mSize, 256);

    // p mode
    EXPECT_EQ(td.pModeInt, 1);

    // M alignment: M=256, 256*4=1024 bytes, already 32-byte aligned => 256 floats
    EXPECT_EQ(td.mAligned, 256);

    // R chunking: with M=256, R=1000 should trigger R chunking
    // rTile should be less than R
    EXPECT_GT(td.rTile, 0);
    EXPECT_LT(td.rTile, 1000);

    // numRChunks should be more than 1
    EXPECT_GT(td.numRChunks, 1);

    // lastRChunkSize should be in [1, rTile]
    EXPECT_GT(td.lastRChunkSize, 0);
    EXPECT_LE(td.lastRChunkSize, td.rTile);

    // Verify consistency: (numRChunks-1)*rTile + lastRChunkSize = R
    EXPECT_EQ((td.numRChunks - 1) * td.rTile + td.lastRChunkSize, 1000);

    // rTileAligned should be >= rTile
    EXPECT_GE(td.rTileAligned, td.rTile);

    // blockDim
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// 2D input: Tiling treats 2D input as B=1
// Input shapes: x1=(4, 5), x2=(3, 5), grad_output=(4, 3), cdist_result=(4, 3)
// Expected: batchSize=1, P=4, R=3, M=5
// --------------------------------------------------------------------------
TEST(CdistGradTiling, Input2D_TreatedAsB1)
{
    auto para = MakeCdistGradPara2D(4, 3, 5, 2.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // 2D input should be treated as B=1
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 4);
    EXPECT_EQ(td.rSize, 3);
    EXPECT_EQ(td.mSize, 5);

    // p mode: p=2 => P_MODE=1
    EXPECT_EQ(td.pModeInt, 1);

    // M alignment: M=5, 5*4=20, aligned to 32 => 8 floats
    EXPECT_EQ(td.mAligned, 8);

    // Multi-core: totalTasks = 1*4 = 4
    EXPECT_GT(td.usedCoreNum, 0);

    // blockDim
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// 2D input with p=1: Verify both 2D handling and p=1 branch
// Input shapes: x1=(3, 10), x2=(5, 10), p=1
// Expected: batchSize=1, P=3, R=5, M=10, P_MODE=0
// --------------------------------------------------------------------------
TEST(CdistGradTiling, Input2D_P1)
{
    auto para = MakeCdistGradPara2D(3, 5, 10, 1.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 3);
    EXPECT_EQ(td.rSize, 5);
    EXPECT_EQ(td.mSize, 10);
    EXPECT_EQ(td.pModeInt, 0);
    EXPECT_EQ(td.mAligned, 16);  // M=10, 10*4=40, aligned to 64 => 16 floats
    EXPECT_EQ(td.rTile, 5);
    EXPECT_EQ(td.numRChunks, 1);
}

// --------------------------------------------------------------------------
// p=1 with larger shape (multi-core verification)
// B=4, P=100, R=10, M=16, fp32, p=1
// Expected: P_MODE=0, multi-core split correct
// --------------------------------------------------------------------------
TEST(CdistGradTiling, P1_MultiCore)
{
    auto para = MakeCdistGradPara3D(4, 100, 10, 16, 1.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.pModeInt, 0);
    EXPECT_EQ(td.batchSize, 4);
    EXPECT_EQ(td.pSize, 100);

    // Multi-core: totalTasks = 400
    EXPECT_GT(td.usedCoreNum, 1);
    int64_t totalTasks = td.batchSize * td.pSize;
    EXPECT_EQ((td.usedCoreNum - 1) * td.tasksPerCore + td.tailCoreTasks, totalTasks);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// p=inf with larger shape
// B=2, P=10, R=20, M=32, fp32, p=inf
// Expected: P_MODE=2, correct tiling
// --------------------------------------------------------------------------
TEST(CdistGradTiling, PInf_LargerShape)
{
    float pInf = std::numeric_limits<float>::infinity();
    auto para = MakeCdistGradPara3D(2, 10, 20, 32, pInf);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.pModeInt, 2);
    EXPECT_EQ(td.batchSize, 2);
    EXPECT_EQ(td.pSize, 10);
    EXPECT_EQ(td.rSize, 20);
    EXPECT_EQ(td.mSize, 32);
    EXPECT_EQ(td.mAligned, 32);  // M=32, 32*4=128, already aligned
    EXPECT_TRUE(std::isinf(td.pValue));
    EXPECT_GT(td.rTile, 0);
    EXPECT_LE(td.rTile, 20);
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// General p with R chunking
// B=1, P=2, R=1000, M=256, fp32, p=3.0
// Expected: P_MODE=3, rTile<R, numRChunks>1
// --------------------------------------------------------------------------
TEST(CdistGradTiling, PGeneral_RChunking)
{
    auto para = MakeCdistGradPara3D(1, 2, 1000, 256, 3.0f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.pModeInt, 3);
    EXPECT_DOUBLE_EQ(td.pValue, 3.0);
    EXPECT_EQ(td.rSize, 1000);
    EXPECT_EQ(td.mAligned, 256);

    // Should trigger R chunking
    EXPECT_GT(td.rTile, 0);
    EXPECT_LT(td.rTile, 1000);
    EXPECT_GT(td.numRChunks, 1);

    // Consistency check
    EXPECT_EQ((td.numRChunks - 1) * td.rTile + td.lastRChunkSize, 1000);
}

// --------------------------------------------------------------------------
// p=0.5 branch selection (fractional p, should be general p)
// B=1, P=2, R=2, M=8, fp32, p=0.5
// Expected: P_MODE=3
// --------------------------------------------------------------------------
TEST(CdistGradTiling, PGeneral_Fractional)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 8, 0.5f);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    EXPECT_EQ(td.pModeInt, 3);
    EXPECT_GT(td.pValue, 0.0);
    EXPECT_LT(td.pValue, 1.0);
}

// ============================================================================
// Iteration 3: fp16 dtype support
// ============================================================================

// --------------------------------------------------------------------------
// UT-T-008: fp16 basic tiling
// B=2, P=4, R=3, M=5, fp16, p=2
// Expected: P_MODE=1, mAligned computed using fp32 element size (same as fp32),
//           cast buffer is added to fixedBytes
// --------------------------------------------------------------------------
TEST(CdistGradTiling, FP16_P2_BasicTiling)
{
    auto para = MakeCdistGradPara3D(2, 4, 3, 5, 2.0f, ge::DT_FLOAT16);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape parameters
    EXPECT_EQ(td.batchSize, 2);
    EXPECT_EQ(td.pSize, 4);
    EXPECT_EQ(td.rSize, 3);
    EXPECT_EQ(td.mSize, 5);

    // p mode: p=2 => P_MODE=1
    EXPECT_EQ(td.pModeInt, 1);
    EXPECT_DOUBLE_EQ(td.pValue, 2.0);

    // M alignment: mAligned is in fp32 element count
    // M=5, sizeof(float)=4, 5*4=20, aligned to 32 => 8 floats (same as fp32 case)
    EXPECT_EQ(td.mAligned, 8);

    // R tile: small R, should fit entirely (even with cast buffer overhead)
    EXPECT_EQ(td.rTile, 3);
    EXPECT_EQ(td.numRChunks, 1);
    EXPECT_EQ(td.lastRChunkSize, 3);

    // Multi-core: totalTasks = B*P = 8
    EXPECT_GT(td.usedCoreNum, 0);
    EXPECT_GT(td.tasksPerCore, 0);
    EXPECT_GT(td.tailCoreTasks, 0);

    // Buffer parameters
    EXPECT_GT(td.rTileAligned, 0);
    EXPECT_GE(td.maskBufSize, 32);
    EXPECT_GE(td.tmpReduceBufSize, 4096);

    // blockDim should match usedCoreNum
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// fp16 + p=1 branch selection
// B=1, P=2, R=2, M=8, fp16, p=1
// Expected: P_MODE=0 (Manhattan distance), fp16 cast buffer present
// --------------------------------------------------------------------------
TEST(CdistGradTiling, FP16_P1_BranchSelection)
{
    auto para = MakeCdistGradPara3D(1, 2, 2, 8, 1.0f, ge::DT_FLOAT16);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 2);
    EXPECT_EQ(td.mSize, 8);

    // p mode: p=1 => P_MODE=0
    EXPECT_EQ(td.pModeInt, 0);
    EXPECT_DOUBLE_EQ(td.pValue, 1.0);

    // M alignment: M=8, sizeof(float)=4, 8*4=32 bytes, already aligned => 8 floats
    EXPECT_EQ(td.mAligned, 8);

    // R tile: small R fits entirely
    EXPECT_EQ(td.rTile, 2);
    EXPECT_EQ(td.numRChunks, 1);
    EXPECT_EQ(td.lastRChunkSize, 2);

    // blockDim should match usedCoreNum
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}

// --------------------------------------------------------------------------
// fp16 + large R chunking
// B=1, P=2, R=1000, M=256, fp16, p=2
// Expected: rTile < R due to UB constraint; fp16 cast buffer reduces
//           available UB space, so rTile should be slightly less than fp32 case
// --------------------------------------------------------------------------
TEST(CdistGradTiling, FP16_P2_RChunking)
{
    auto para = MakeCdistGradPara3D(1, 2, 1000, 256, 2.0f, ge::DT_FLOAT16);

    TilingInfo info;
    CdistGradTilingData td;
    ASSERT_TRUE(RunTilingAndGetData(para, info, td));

    // Shape
    EXPECT_EQ(td.batchSize, 1);
    EXPECT_EQ(td.pSize, 2);
    EXPECT_EQ(td.rSize, 1000);
    EXPECT_EQ(td.mSize, 256);

    // p mode
    EXPECT_EQ(td.pModeInt, 1);

    // M alignment: M=256, 256*4=1024 bytes, already 32-byte aligned => 256 floats
    EXPECT_EQ(td.mAligned, 256);

    // R chunking should be triggered
    EXPECT_GT(td.rTile, 0);
    EXPECT_LT(td.rTile, 1000);
    EXPECT_GT(td.numRChunks, 1);

    // lastRChunkSize should be in [1, rTile]
    EXPECT_GT(td.lastRChunkSize, 0);
    EXPECT_LE(td.lastRChunkSize, td.rTile);

    // Verify consistency: (numRChunks-1)*rTile + lastRChunkSize = R
    EXPECT_EQ((td.numRChunks - 1) * td.rTile + td.lastRChunkSize, 1000);

    // rTileAligned should be >= rTile
    EXPECT_GE(td.rTileAligned, td.rTile);

    // Compare with fp32: fp16 rTile should be <= fp32 rTile due to cast buffer
    // Run fp32 version for comparison
    auto paraFp32 = MakeCdistGradPara3D(1, 2, 1000, 256, 2.0f, ge::DT_FLOAT);
    TilingInfo infoFp32;
    CdistGradTilingData tdFp32;
    ASSERT_TRUE(RunTilingAndGetData(paraFp32, infoFp32, tdFp32));
    EXPECT_LE(td.rTile, tdFp32.rTile);

    // blockDim
    EXPECT_EQ(static_cast<int64_t>(info.blockNum), td.usedCoreNum);
}
