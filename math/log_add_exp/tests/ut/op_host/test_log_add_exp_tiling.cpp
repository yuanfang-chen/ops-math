/**
 * \file test_log_add_exp_tiling.cpp
 * \brief LogAddExp tiling UT tests - Iteration 1
 *
 * Covers:
 *   - fp32 non-broadcast path (core path)
 *   - Unsupported dtype failure
 *   - Various shape sizes (small, medium, large)
 *   - Scalar input handling
 *   - TilingData field validation via ExecuteTiling
 */

#include <iostream>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "log_add_exp_tiling_data.h"

using namespace std;
using namespace ge;

class LogAddExpTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "LogAddExpTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "LogAddExpTiling TearDown" << std::endl;
    }
};

// Helper: create a LogAddExpCompileInfo (empty, matching the tiling code)
struct LogAddExpCompileInfo {};

// ============================================================================
// Success Cases: fp32 non-broadcast path
// ============================================================================

// Test 1: Basic fp32 tiling with a medium-sized 2D shape
TEST_F(LogAddExpTiling, fp32_basic_2d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    // Use ExecuteTiling to verify tiling data fields programmatically
    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    // Verify tiling key = 0 (FP32 mode)
    EXPECT_EQ(tilingInfo.tilingKey, 0);

    // Verify tiling data fields
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(LogAddExpTilingData));
    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());

    // totalLength = 8 * 128 = 1024
    EXPECT_EQ(td->totalLength, 1024);
    // blockFactor > 0
    EXPECT_GT(td->blockFactor, 0);
    // ubFactor > 0
    EXPECT_GT(td->ubFactor, 0);
    // needBroadcast = 0 (iteration 1: always non-broadcast)
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 2: fp32 with a 1D shape
TEST_F(LogAddExpTiling, fp32_1d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 256);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 3: fp32 with a large 4D shape
TEST_F(LogAddExpTiling, fp32_large_4d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    // totalLength = 2 * 16 * 32 * 64 = 65536
    EXPECT_EQ(td->totalLength, 65536);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);

    // blockFactor should satisfy: CeilDiv(totalLength, coreNum) where coreNum=64
    // blockFactor = CeilDiv(65536, 64) = 1024
    EXPECT_EQ(td->blockFactor, 1024);
}

// Test 4: fp32 with a small shape (fewer elements than cores)
TEST_F(LogAddExpTiling, fp32_small_shape_fewer_than_cores)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 4);
    // With 4 elements and 64 cores, blockFactor = CeilDiv(4, 64) = 1
    EXPECT_EQ(td->blockFactor, 1);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);

    // blockNum should be CeilDiv(4, 1) = 4
    EXPECT_EQ(tilingInfo.blockNum, static_cast<size_t>(4));
}

// Test 5: fp32 scalar input (0-dim tensor treated as {1})
TEST_F(LogAddExpTiling, fp32_scalar_input)
{
    LogAddExpCompileInfo compileInfo;
    // Scalar: empty shape dimensions
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    // Scalar reshaped to {1}, so totalLength = 1
    EXPECT_EQ(td->totalLength, 1);
    EXPECT_EQ(td->blockFactor, 1);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 6: Verify workspace is correctly set
TEST_F(LogAddExpTiling, fp32_workspace_check)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    // Use the standard ExecuteTestCase with workspace check
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// ============================================================================
// Failure Cases
// ============================================================================

// Test 7: Unsupported dtype (DT_DOUBLE) should return GRAPH_FAILED
TEST_F(LogAddExpTiling, unsupported_dtype_double)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// Test 8: Unsupported dtype (DT_INT32) should return GRAPH_FAILED
TEST_F(LogAddExpTiling, unsupported_dtype_int32)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

// ============================================================================
// TilingKey Selection Tests (iteration 1 pre-validation)
// ============================================================================

// Test 9: fp16 dtype should select TilingKey=1
TEST_F(LogAddExpTiling, fp16_tiling_key_selection)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    uint64_t expectTilingKey = 1; // LOG_ADD_EXP_TPL_SCH_MODE_FP16
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 10: bf16 dtype should select TilingKey=2
TEST_F(LogAddExpTiling, bf16_tiling_key_selection)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{32, 64}, {32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{32, 64}, {32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{32, 64}, {32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    uint64_t expectTilingKey = 2; // LOG_ADD_EXP_TPL_SCH_MODE_BF16
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// ============================================================================
// Iteration 2: TilingData Validation for fp16/bf16
// ============================================================================

// Test 11: fp16 TilingData field validation
TEST_F(LogAddExpTiling, fp16_tiling_data_validation)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 1);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 1024);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 12: bf16 TilingData field validation
TEST_F(LogAddExpTiling, bf16_tiling_data_validation)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8, 128}, {8, 128}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{8, 128}, {8, 128}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{8, 128}, {8, 128}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 2);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 1024);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 13: fp16 with 1D shape
TEST_F(LogAddExpTiling, fp16_1d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{256}, {256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{256}, {256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{256}, {256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 1);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 256);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 14: bf16 with 1D shape
TEST_F(LogAddExpTiling, bf16_1d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{256}, {256}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{256}, {256}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{256}, {256}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 2);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 256);
    EXPECT_GT(td->blockFactor, 0);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 15: fp16 with large 4D shape
TEST_F(LogAddExpTiling, fp16_large_4d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 1);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 65536);
    EXPECT_EQ(td->blockFactor, 1024);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 16: bf16 with large 4D shape
TEST_F(LogAddExpTiling, bf16_large_4d_shape)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{2, 16, 32, 64}, {2, 16, 32, 64}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 2);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 65536);
    EXPECT_EQ(td->blockFactor, 1024);
    EXPECT_GT(td->ubFactor, 0);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 17: fp16 scalar input
TEST_F(LogAddExpTiling, fp16_scalar_input)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 1);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 1);
    EXPECT_EQ(td->blockFactor, 1);
    EXPECT_EQ(td->needBroadcast, 0);
}

// Test 18: bf16 scalar input
TEST_F(LogAddExpTiling, bf16_scalar_input)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 2);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 1);
    EXPECT_EQ(td->blockFactor, 1);
    EXPECT_EQ(td->needBroadcast, 0);
}

// ============================================================================
// Iteration 3: Broadcast Scenarios
// ============================================================================

// Test 19: fp32 broadcast - scalar + 1D
TEST_F(LogAddExpTiling, fp32_broadcast_scalar_1d)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 8);
    EXPECT_EQ(td->needBroadcast, 1);

    // Verify broadcast shapes
    EXPECT_EQ(td->xShape[0], 1);
    EXPECT_EQ(td->yShape[0], 8);
    EXPECT_EQ(td->outShape[0], 8);

    // Verify strides (x is scalar, stride=0)
    EXPECT_EQ(td->xStrides[0], 0);
    EXPECT_EQ(td->yStrides[0], 1);
}

// Test 20: fp32 broadcast - 1D + 2D
TEST_F(LogAddExpTiling, fp32_broadcast_1d_2d)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 32);
    EXPECT_EQ(td->needBroadcast, 1);

    // Verify broadcast shapes (x: [1, 8], y: [4, 8], out: [4, 8])
    EXPECT_EQ(td->xShape[0], 1);
    EXPECT_EQ(td->xShape[1], 8);
    EXPECT_EQ(td->yShape[0], 4);
    EXPECT_EQ(td->yShape[1], 8);
    EXPECT_EQ(td->outShape[0], 4);
    EXPECT_EQ(td->outShape[1], 8);

    // Verify strides (x broadcasts on dim 0, stride=0)
    EXPECT_EQ(td->xStrides[0], 0);
    EXPECT_EQ(td->xStrides[1], 1);
}

// Test 21: fp32 broadcast - 2D + 3D
TEST_F(LogAddExpTiling, fp32_broadcast_2d_3d)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 4, 8}, {2, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 64);
    EXPECT_EQ(td->needBroadcast, 1);

    // Verify broadcast shapes (x: [1, 4, 8], y: [2, 4, 8], out: [2, 4, 8])
    EXPECT_EQ(td->xShape[0], 1);
    EXPECT_EQ(td->xShape[1], 4);
    EXPECT_EQ(td->xShape[2], 8);
    EXPECT_EQ(td->yShape[0], 2);
    EXPECT_EQ(td->yShape[1], 4);
    EXPECT_EQ(td->yShape[2], 8);
}

// Test 22: fp32 broadcast - size-1 dimension
TEST_F(LogAddExpTiling, fp32_broadcast_size1_dim)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{4, 1}, {4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 32);
    EXPECT_EQ(td->needBroadcast, 1);

    // Verify strides (x broadcasts on dim 1, stride=0)
    EXPECT_EQ(td->xStrides[1], 0);
}

// Test 23: fp16 broadcast - scalar + 2D
TEST_F(LogAddExpTiling, fp16_broadcast_scalar_2d)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 1);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 32);
    EXPECT_EQ(td->needBroadcast, 1);
}

// Test 24: bf16 broadcast - 1D + 2D
TEST_F(LogAddExpTiling, bf16_broadcast_1d_2d)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{8}, {8}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 2);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 32);
    EXPECT_EQ(td->needBroadcast, 1);
}

// Test 25: fp32 broadcast - both inputs broadcast
TEST_F(LogAddExpTiling, fp32_broadcast_both_inputs)
{
    LogAddExpCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "LogAddExp",
        {
            {{{4, 1}, {4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 8}, {1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {},
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(success);

    EXPECT_EQ(tilingInfo.tilingKey, 0);

    const LogAddExpTilingData* td = reinterpret_cast<const LogAddExpTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalLength, 32);
    EXPECT_EQ(td->needBroadcast, 1);

    // Verify shapes
    EXPECT_EQ(td->xShape[0], 4);
    EXPECT_EQ(td->xShape[1], 1);
    EXPECT_EQ(td->yShape[0], 1);
    EXPECT_EQ(td->yShape[1], 8);
    EXPECT_EQ(td->outShape[0], 4);
    EXPECT_EQ(td->outShape[1], 8);

    // Verify strides
    EXPECT_EQ(td->xStrides[1], 0);
    EXPECT_EQ(td->yStrides[0], 0);
}
