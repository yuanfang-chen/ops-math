/**
 * Complex operator - Tiling UT
 *
 * Iteration 1: Same-shape fp32 core path tests (cases 1-4)
 * - Verify totalLength, blockFactor, ubFactor are computed correctly
 * - Verify broadcastMode = 0 for same-shape inputs
 * - Verify usedCoreNum > 0
 *
 * Iteration 2: Broadcast fp32 Tiling branch tests (cases 5-14)
 * - Verify broadcastMode = 1 for different-shape inputs
 * - Verify dimNum, outShape, realStride, imagStride are computed correctly
 * - Verify totalLength, blockFactor, ubFactor for broadcast mode
 * - Scenarios: single-dim broadcast, bidirectional broadcast, dimension fill,
 *   high-dim broadcast, scalar broadcast, large broadcast (multi-core)
 *
 * Iteration 3: FP16 + Boundary tests (cases 15-26)
 * - FP16 no-broadcast: verify UB calculation with typeSize=2
 * - FP16 broadcast: verify broadcast strides + UB calculation for fp16
 * - Empty tensor: totalLength=0, early return (blockFactor=0, ubFactor=0)
 * - Non-aligned lengths: shapes like [3], [5], [3,5]
 * - Single element and 8D max dimension
 */

#include <iostream>
#include <cstring>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "complex_tiling_data.h"

using namespace std;
using namespace ge;

class ComplexTiling : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "ComplexTiling SetUp" << std::endl;
    }

    static void TearDownTestCase()
    {
        std::cout << "ComplexTiling TearDown" << std::endl;
    }
};

// Helper: Execute tiling and extract ComplexTilingData
static bool RunTilingAndGetData(const gert::TilingContextPara& para,
                                 TilingInfo& info,
                                 ComplexTilingData& data)
{
    bool ok = ExecuteTiling(para, info);
    if (!ok) {
        return false;
    }
    if (info.tilingDataSize < sizeof(ComplexTilingData)) {
        return false;
    }
    std::memcpy(&data, info.tilingData.get(), sizeof(ComplexTilingData));
    return true;
}

/**
 * Test case 1: Same shape [4,8] fp32
 * - totalLength = 4 * 8 = 32
 * - broadcastMode = 0
 * - blockFactor = CeilDiv(32, 64) = 1
 * - ubFactor > 0
 * - usedCoreNum > 0
 */
TEST_F(ComplexTiling, same_shape_4x8_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [4,8] fp32
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [4,8] fp32
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_COMPLEX64, ge::FORMAT_ND},  // out: [4,8] complex64
        },
        {/* no attrs */},
        &compileInfo,
        64,     // coreNum
        262144, // ubSize (256KB)
        4096);  // tilingDataSize

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    // Verify basic tiling parameters
    EXPECT_EQ(tilingData.totalLength, 32);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);  // CeilDiv(32, 64) = 1
    EXPECT_GT(tilingData.ubFactor, 0);

    // Verify usedCoreNum > 0 (blockNum from tiling context)
    EXPECT_GT(tilingInfo.blockNum, 0u);
}

/**
 * Test case 2: Same shape [16] 1D fp32
 * - totalLength = 16
 * - broadcastMode = 0
 * - blockFactor = CeilDiv(16, 64) = 1
 */
TEST_F(ComplexTiling, same_shape_1d_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16}, {16}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 16);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingData.ubFactor, 0);
    EXPECT_GT(tilingInfo.blockNum, 0u);
}

/**
 * Test case 3: Larger same shape to verify multi-core split
 * Shape [128, 256] fp32 -> totalLength = 32768
 * - blockFactor = CeilDiv(32768, 64) = 512
 * - usedCoreNum = CeilDiv(32768, 512) = 64
 * - Double buffer should be used (32768 > 1024)
 * - bufferCoeff = 8
 * - FloorDiv(262144/4, 8) = 8192
 * - FloorAlign(8192, 32) = 8192
 */
TEST_F(ComplexTiling, same_shape_large_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{128, 256}, {128, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{128, 256}, {128, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{128, 256}, {128, 256}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 32768);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 512);  // CeilDiv(32768, 64)

    // Double buffer (totalLength > 1024): bufferCoeff = 8
    // FloorDiv(262144/4, 8) = 8192
    // FloorAlign(8192, 32) = 8192
    EXPECT_EQ(tilingData.ubFactor, 8192);

    // usedCoreNum = CeilDiv(32768, 512) = 64
    EXPECT_EQ(tilingInfo.blockNum, 64u);
}

/**
 * Test case 4: Workspace should be 0
 */
TEST_F(ComplexTiling, workspace_is_zero)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    // Workspace should be 0 for same-shape case
    if (!tilingInfo.workspaceSizes.empty()) {
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
    }
}

// =====================================================================================
// Iteration 2: Broadcast Tiling UT Cases
// =====================================================================================

/**
 * Test case 5: Single-dim broadcast [3,4] + [1,4] -> [3,4]
 * imag dim0 is 1, gets broadcast to 3
 *
 * Broadcast analysis:
 *   realShape = [3,4], imagShape = [1,4], maxDim = 2
 *   outShape = [3, 4], totalLength = 12
 *
 *   Stride computation (from right to left):
 *     d=1: realDim=4, imagDim=4 => realStride[1]=1, imagStride[1]=1; realAcc=4, imagAcc=4
 *     d=0: realDim=3, imagDim=1 => realStride[0]=4, imagStride[0]=0; realAcc=12, imagAcc=4
 *
 *   blockFactor = CeilDiv(12, 64) = 1
 *   totalLength=12 <= 1024, so single buffer: bufferCoeff=2 (broadcast mode)
 *   ubFactor = FloorAlign(FloorDiv(262144/4, 2), 8) = FloorAlign(32768, 8) = 32768
 */
TEST_F(ComplexTiling, broadcast_3x4_1x4_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,4]
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [1,4]
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    // Verify broadcast mode is enabled
    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);

    // Verify broadcast output shape
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);

    // Verify totalLength
    EXPECT_EQ(tilingData.totalLength, 12);

    // Verify broadcast strides
    // real [3,4]: no broadcast, normal strides [4, 1]
    EXPECT_EQ(tilingData.realStride[0], 4);
    EXPECT_EQ(tilingData.realStride[1], 1);
    // imag [1,4]: dim0 broadcast, strides [0, 1]
    EXPECT_EQ(tilingData.imagStride[0], 0);
    EXPECT_EQ(tilingData.imagStride[1], 1);

    // Verify blockFactor and usedCoreNum
    EXPECT_EQ(tilingData.blockFactor, 1);  // CeilDiv(12, 64) = 1
    EXPECT_GT(tilingInfo.blockNum, 0u);

    // Verify ubFactor > 0 (single buffer: bufferCoeff=2)
    EXPECT_GT(tilingData.ubFactor, 0);
}

/**
 * Test case 6: Bidirectional broadcast [3,1] + [1,4] -> [3,4]
 * Both inputs need broadcast on different dimensions
 *
 * Broadcast analysis:
 *   realShape = [3,1], imagShape = [1,4], maxDim = 2
 *   outShape = [3, 4], totalLength = 12
 *
 *   Stride computation (from right to left):
 *     d=1: realDim=1, imagDim=4 => realStride[1]=0, imagStride[1]=1; realAcc=1, imagAcc=4
 *     d=0: realDim=3, imagDim=1 => realStride[0]=1, imagStride[0]=0; realAcc=3, imagAcc=4
 */
TEST_F(ComplexTiling, broadcast_3x1_1x4_bidirectional_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 1}, {3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,1]
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [1,4]
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);
    EXPECT_EQ(tilingData.totalLength, 12);

    // real [3,1]: dim1 broadcast
    // Stride: d=1: realDim=1 => realStride[1]=0, d=0: realDim=3 => realStride[0]=realAcc=1
    EXPECT_EQ(tilingData.realStride[0], 1);
    EXPECT_EQ(tilingData.realStride[1], 0);
    // imag [1,4]: dim0 broadcast
    // Stride: d=1: imagDim=4 => imagStride[1]=1, d=0: imagDim=1 => imagStride[0]=0
    EXPECT_EQ(tilingData.imagStride[0], 0);
    EXPECT_EQ(tilingData.imagStride[1], 1);

    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingInfo.blockNum, 0u);
}

/**
 * Test case 7: Dimension fill broadcast [4] + [3,4] -> [3,4]
 * real is 1D, imag is 2D. real gets left-padded with 1: [1,4] -> broadcast to [3,4]
 *
 * Broadcast analysis:
 *   realShape = [4] (1D), imagShape = [3,4] (2D), maxDim = 2
 *   Aligned: real -> [1, 4], imag -> [3, 4]
 *   outShape = [3, 4], totalLength = 12
 *
 *   Stride computation (from right to left):
 *     d=1: realDim=4, imagDim=4 => realStride[1]=1, imagStride[1]=1; realAcc=4, imagAcc=4
 *     d=0: realDim=1(padded), imagDim=3 => realStride[0]=0, imagStride[0]=4
 */
TEST_F(ComplexTiling, broadcast_dimfill_1d_2d_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{4}, {4}}, ge::DT_FLOAT, ge::FORMAT_ND},          // real: [4]
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},   // imag: [3,4]
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);
    EXPECT_EQ(tilingData.totalLength, 12);

    // real [4] aligned to [1,4]: dim0 padded/broadcast
    EXPECT_EQ(tilingData.realStride[0], 0);
    EXPECT_EQ(tilingData.realStride[1], 1);
    // imag [3,4]: no broadcast
    EXPECT_EQ(tilingData.imagStride[0], 4);
    EXPECT_EQ(tilingData.imagStride[1], 1);
}

/**
 * Test case 8: High-dim broadcast [5,3,4] + [3,4] -> [5,3,4]
 * 3D + 2D broadcast. imag left-padded to [1,3,4].
 *
 * Broadcast analysis:
 *   realShape = [5,3,4], imagShape = [3,4], maxDim = 3
 *   Aligned: real -> [5,3,4], imag -> [1,3,4]
 *   outShape = [5, 3, 4], totalLength = 60
 *
 *   Stride computation (from right to left):
 *     d=2: realDim=4, imagDim=4 => realStride[2]=1, imagStride[2]=1; realAcc=4, imagAcc=4
 *     d=1: realDim=3, imagDim=3 => realStride[1]=4, imagStride[1]=4; realAcc=12, imagAcc=12
 *     d=0: realDim=5, imagDim=1 => realStride[0]=12, imagStride[0]=0
 */
TEST_F(ComplexTiling, broadcast_highdim_3d_2d_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{5, 3, 4}, {5, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [5,3,4]
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},         // imag: [3,4]
        },
        {
            {{{5, 3, 4}, {5, 3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 3u);
    EXPECT_EQ(tilingData.outShape[0], 5);
    EXPECT_EQ(tilingData.outShape[1], 3);
    EXPECT_EQ(tilingData.outShape[2], 4);
    EXPECT_EQ(tilingData.totalLength, 60);

    // real [5,3,4]: no broadcast
    EXPECT_EQ(tilingData.realStride[0], 12);
    EXPECT_EQ(tilingData.realStride[1], 4);
    EXPECT_EQ(tilingData.realStride[2], 1);
    // imag [3,4] aligned to [1,3,4]: dim0 broadcast
    EXPECT_EQ(tilingData.imagStride[0], 0);
    EXPECT_EQ(tilingData.imagStride[1], 4);
    EXPECT_EQ(tilingData.imagStride[2], 1);

    EXPECT_EQ(tilingData.blockFactor, 1);  // CeilDiv(60, 64) = 1
    EXPECT_GT(tilingInfo.blockNum, 0u);
}

/**
 * Test case 9: Scalar broadcast - real is scalar [1] + imag [8] -> [8]
 * Scalar is treated as [1] by EnsureNotScalar, then broadcast with [8].
 *
 * Broadcast analysis:
 *   realShape = [1], imagShape = [8], maxDim = 1
 *   outShape = [8], totalLength = 8
 *
 *   Stride computation (from right to left):
 *     d=0: realDim=1, imagDim=8 => realStride[0]=0, imagStride[0]=1
 */
TEST_F(ComplexTiling, broadcast_scalar_real_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [1] (scalar-like)
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [8]
        },
        {
            {{{8}, {8}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 1u);
    EXPECT_EQ(tilingData.outShape[0], 8);
    EXPECT_EQ(tilingData.totalLength, 8);

    // real [1]: broadcast
    EXPECT_EQ(tilingData.realStride[0], 0);
    // imag [8]: no broadcast
    EXPECT_EQ(tilingData.imagStride[0], 1);
}

/**
 * Test case 10: Multi-dim bidirectional broadcast [2,1,4] + [1,3,1] -> [2,3,4]
 *
 * Broadcast analysis:
 *   realShape = [2,1,4], imagShape = [1,3,1], maxDim = 3
 *   outShape = [2, 3, 4], totalLength = 24
 *
 *   Stride computation (from right to left):
 *     d=2: realDim=4, imagDim=1 => realStride[2]=1, imagStride[2]=0; realAcc=4, imagAcc=1
 *     d=1: realDim=1, imagDim=3 => realStride[1]=0, imagStride[1]=1; realAcc=4, imagAcc=3
 *     d=0: realDim=2, imagDim=1 => realStride[0]=4, imagStride[0]=0
 */
TEST_F(ComplexTiling, broadcast_multidim_bidirectional_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{2, 1, 4}, {2, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [2,1,4]
            {{{1, 3, 1}, {1, 3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [1,3,1]
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 3u);
    EXPECT_EQ(tilingData.outShape[0], 2);
    EXPECT_EQ(tilingData.outShape[1], 3);
    EXPECT_EQ(tilingData.outShape[2], 4);
    EXPECT_EQ(tilingData.totalLength, 24);

    // real [2,1,4]: dim1 broadcast
    EXPECT_EQ(tilingData.realStride[0], 4);
    EXPECT_EQ(tilingData.realStride[1], 0);
    EXPECT_EQ(tilingData.realStride[2], 1);
    // imag [1,3,1]: dim0 and dim2 broadcast
    EXPECT_EQ(tilingData.imagStride[0], 0);
    EXPECT_EQ(tilingData.imagStride[1], 1);
    EXPECT_EQ(tilingData.imagStride[2], 0);
}

/**
 * Test case 11: Scalar broadcast to 2D - [1] + [3,4] -> [3,4]
 * real scalar (1 element) broadcast with 2D imag
 *
 * Broadcast analysis:
 *   realShape = [1] (1D), imagShape = [3,4] (2D), maxDim = 2
 *   Aligned: real -> [1, 1], imag -> [3, 4]
 *   outShape = [3, 4], totalLength = 12
 *
 *   Stride computation (from right to left):
 *     d=1: realDim=1(padded), imagDim=4 => realStride[1]=0, imagStride[1]=1; realAcc=1, imagAcc=4
 *     d=0: realDim=1, imagDim=3 => realStride[0]=0, imagStride[0]=4
 */
TEST_F(ComplexTiling, broadcast_scalar_to_2d_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},          // real: [1]
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},   // imag: [3,4]
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);
    EXPECT_EQ(tilingData.totalLength, 12);

    // real [1] aligned to [1,1]: fully broadcast
    EXPECT_EQ(tilingData.realStride[0], 0);
    EXPECT_EQ(tilingData.realStride[1], 0);
    // imag [3,4]: no broadcast
    EXPECT_EQ(tilingData.imagStride[0], 4);
    EXPECT_EQ(tilingData.imagStride[1], 1);
}

/**
 * Test case 12: Large broadcast to verify multi-core + double buffer
 * [1,64] + [32,64] -> [32,64], totalLength = 2048
 *
 * Broadcast analysis:
 *   realShape = [1,64], imagShape = [32,64], maxDim = 2
 *   outShape = [32, 64], totalLength = 2048
 *
 *   Stride computation (from right to left):
 *     d=1: realDim=64, imagDim=64 => realStride[1]=1, imagStride[1]=1; realAcc=64, imagAcc=64
 *     d=0: realDim=1, imagDim=32 => realStride[0]=0, imagStride[0]=64
 *
 *   totalLength=2048 > 1024, so double buffer: bufferCoeff=4 (broadcast mode)
 *   ubFactor = FloorAlign(FloorDiv(262144/4, 4), 8) = FloorAlign(16384, 8) = 16384
 *   blockFactor = CeilDiv(2048, 64) = 32
 *   usedCoreNum = CeilDiv(2048, 32) = 64
 */
TEST_F(ComplexTiling, broadcast_large_multicore_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1, 64}, {1, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},    // real: [1,64]
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [32,64]
        },
        {
            {{{32, 64}, {32, 64}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 32);
    EXPECT_EQ(tilingData.outShape[1], 64);
    EXPECT_EQ(tilingData.totalLength, 2048);

    // real [1,64]: dim0 broadcast
    EXPECT_EQ(tilingData.realStride[0], 0);
    EXPECT_EQ(tilingData.realStride[1], 1);
    // imag [32,64]: no broadcast
    EXPECT_EQ(tilingData.imagStride[0], 64);
    EXPECT_EQ(tilingData.imagStride[1], 1);

    // Multi-core split verification
    EXPECT_EQ(tilingData.blockFactor, 32);  // CeilDiv(2048, 64) = 32
    EXPECT_EQ(tilingInfo.blockNum, 64u);    // CeilDiv(2048, 32) = 64

    // Double buffer broadcast with UB preload: realBufElems=64, imagBufElems=2048
    // preloadBytes=8448, remainBytes=253696, /4=63424, FloorDiv(63424,4)=15856
    // FloorAlign(15856, 32) = 15840
    EXPECT_EQ(tilingData.ubFactor, 15840);
}

/**
 * Test case 13: Single-dim broadcast - real dim1 broadcast [3,1] + [3,4] -> [3,4]
 *
 * Broadcast analysis:
 *   realShape = [3,1], imagShape = [3,4], maxDim = 2
 *   outShape = [3, 4], totalLength = 12
 *
 *   Stride computation (from right to left):
 *     d=1: realDim=1, imagDim=4 => realStride[1]=0, imagStride[1]=1; realAcc=1, imagAcc=4
 *     d=0: realDim=3, imagDim=3 => realStride[0]=1, imagStride[0]=4
 */
TEST_F(ComplexTiling, broadcast_3x1_3x4_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 1}, {3, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,1]
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [3,4]
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);
    EXPECT_EQ(tilingData.totalLength, 12);

    // real [3,1]: dim1 broadcast
    EXPECT_EQ(tilingData.realStride[0], 1);
    EXPECT_EQ(tilingData.realStride[1], 0);
    // imag [3,4]: no broadcast
    EXPECT_EQ(tilingData.imagStride[0], 4);
    EXPECT_EQ(tilingData.imagStride[1], 1);
}

/**
 * Test case 14: Workspace should be 0 for broadcast case
 */
TEST_F(ComplexTiling, broadcast_workspace_is_zero)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [3,4]
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [1,4]
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    // Workspace should be 0 for broadcast case too
    if (!tilingInfo.workspaceSizes.empty()) {
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 0u);
    }
}

// =====================================================================================
// Iteration 3: FP16 + Boundary Tiling UT Cases
// =====================================================================================

/**
 * Test case 15: FP16 no-broadcast same shape [4,8]
 * - dtype = DT_FLOAT16, typeSize = 2
 * - totalLength = 32
 * - broadcastMode = 0
 * - totalLength=32 <= 1024, single buffer: bufferCoeff=4
 * - ubFactor = FloorAlign(FloorDiv(262144/2, 4), 32) = FloorAlign(32768, 32) = 32768
 */
TEST_F(ComplexTiling, fp16_same_shape_4x8)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // real: [4,8] fp16
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // imag: [4,8] fp16
        },
        {
            {{{4, 8}, {4, 8}}, ge::DT_COMPLEX32, ge::FORMAT_ND},  // out: [4,8] complex32
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 32);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);  // CeilDiv(32, 64) = 1
    // Single buffer (32 <= 1024): bufferCoeff = 4
    // FloorDiv(262144/2, 4) = 32768
    // FloorAlign(32768, 32) = 32768
    EXPECT_EQ(tilingData.ubFactor, 32768);
    EXPECT_GT(tilingInfo.blockNum, 0u);
}

/**
 * Test case 16: FP16 no-broadcast large shape [128,256] -- multi-core + double buffer
 * - dtype = DT_FLOAT16, typeSize = 2
 * - totalLength = 32768
 * - broadcastMode = 0
 * - Double buffer (32768 > 1024): bufferCoeff=8
 * - FloorDiv(262144/2, 8) = 16384
 * - FloorAlign(16384, 32) = 16384
 * - blockFactor = CeilDiv(32768, 64) = 512
 * - usedCoreNum = CeilDiv(32768, 512) = 64
 */
TEST_F(ComplexTiling, fp16_same_shape_large_128x256)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{128, 256}, {128, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{128, 256}, {128, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{128, 256}, {128, 256}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 32768);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 512);  // CeilDiv(32768, 64) = 512
    // Double buffer: bufferCoeff = 8
    // FloorDiv(262144/2, 8) = 16384
    // FloorAlign(16384, 32) = 16384
    EXPECT_EQ(tilingData.ubFactor, 16384);
    EXPECT_EQ(tilingInfo.blockNum, 64u);
}

/**
 * Test case 17: FP16 broadcast [3,4] + [1,4] -> [3,4]
 * - dtype = DT_FLOAT16
 * - Verify broadcast params are identical to fp32 (strides/shapes are dtype-independent)
 * - UB calculation differs: typeSize=2
 * - Broadcast path: preloadBytes=(16+16)*2=64, remainBytes=262080
 * - outBufCoeff=4, FloorDiv(131040,4)=32760, FloorAlign(32760,32)=32736
 */
TEST_F(ComplexTiling, fp16_broadcast_3x4_1x4)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // real: [3,4] fp16
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // imag: [1,4] fp16
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);
    EXPECT_EQ(tilingData.totalLength, 12);

    // Broadcast strides are dtype-independent (same as fp32)
    EXPECT_EQ(tilingData.realStride[0], 4);
    EXPECT_EQ(tilingData.realStride[1], 1);
    EXPECT_EQ(tilingData.imagStride[0], 0);
    EXPECT_EQ(tilingData.imagStride[1], 1);

    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingInfo.blockNum, 0u);
    // Single buffer broadcast with UB preload: realBufElems=16, imagBufElems=16
    // preloadBytes=64, remainBytes=262080, remainElems=131040
    // outBufCoeff=4 (2 interleave * 2 BUFFER_NUM), FloorDiv(131040,4)=32760
    // FloorAlign(32760, 32) = 32736
    EXPECT_EQ(tilingData.ubFactor, 32736);
}

/**
 * Test case 18: FP16 broadcast bidirectional [3,1] + [1,4] -> [3,4]
 * - Verify stride calculation is correct for fp16 bidirectional broadcast
 */
TEST_F(ComplexTiling, fp16_broadcast_3x1_1x4_bidirectional)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 1}, {3, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 4}, {1, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 2u);
    EXPECT_EQ(tilingData.outShape[0], 3);
    EXPECT_EQ(tilingData.outShape[1], 4);
    EXPECT_EQ(tilingData.totalLength, 12);

    // real [3,1]: dim1 broadcast
    EXPECT_EQ(tilingData.realStride[0], 1);
    EXPECT_EQ(tilingData.realStride[1], 0);
    // imag [1,4]: dim0 broadcast
    EXPECT_EQ(tilingData.imagStride[0], 0);
    EXPECT_EQ(tilingData.imagStride[1], 1);
}

/**
 * Test case 19: Empty tensor -- shape [0] (no-broadcast)
 * - totalLength = 0
 * - blockFactor = 0, ubFactor = 0
 * - blockDim = 1 (launch at least 1 core)
 * - Tiling should return GRAPH_SUCCESS (early return path)
 */
TEST_F(ComplexTiling, empty_tensor_shape_0)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [0]
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [0]
        },
        {
            {{{0}, {0}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 0);
    EXPECT_EQ(tilingData.blockFactor, 0);
    EXPECT_EQ(tilingData.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);  // At least 1 core
}

/**
 * Test case 20: Empty tensor broadcast -- [0,4] + [0,1] -> [0,4]
 * - outShape = [max(0,0), max(4,1)] = [0, 4]
 * - totalLength = 0 (dim 0 is zero)
 * - Early return path with broadcast mode
 */
TEST_F(ComplexTiling, empty_tensor_broadcast_0x4_0x1)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{0, 4}, {0, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [0,4]
            {{{0, 1}, {0, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [0,1]
        },
        {
            {{{0, 4}, {0, 4}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 0);
    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.blockFactor, 0);
    EXPECT_EQ(tilingData.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
}

/**
 * Test case 21: Non-aligned length [3] fp32
 * - totalLength = 3 (not aligned to 32 bytes)
 * - broadcastMode = 0
 * - blockFactor = CeilDiv(3, 64) = 1
 * - Single buffer: bufferCoeff=4
 * - ubFactor = FloorAlign(FloorDiv(262144/4, 4), 32) = FloorAlign(16384, 32) = 16384
 */
TEST_F(ComplexTiling, nonaligned_shape_3_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{3}, {3}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 3);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingData.ubFactor, 0);
    EXPECT_GT(tilingInfo.blockNum, 0u);
}

/**
 * Test case 22: Non-aligned 2D shape [3,5] fp32
 * - totalLength = 15 (not aligned to 32 bytes)
 * - broadcastMode = 0
 */
TEST_F(ComplexTiling, nonaligned_shape_3x5_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 5}, {3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{3, 5}, {3, 5}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 15);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingData.ubFactor, 0);
}

/**
 * Test case 23: Single element [1] fp32
 * - totalLength = 1 (smallest valid non-empty tensor)
 * - broadcastMode = 0
 * - blockFactor = CeilDiv(1, 64) = 1
 */
TEST_F(ComplexTiling, single_element_shape_1_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1}, {1}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 1);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingData.ubFactor, 0);
    EXPECT_EQ(tilingInfo.blockNum, 1u);  // Only 1 core needed
}

/**
 * Test case 24: Non-aligned length [5] fp16
 * - dtype = DT_FLOAT16, typeSize = 2
 * - totalLength = 5 (not aligned to 32 bytes for fp16)
 */
TEST_F(ComplexTiling, fp16_nonaligned_shape_5)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{5}, {5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{5}, {5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{5}, {5}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 5);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingData.ubFactor, 0);
}

/**
 * Test case 25: FP16 large broadcast [1,64] + [32,64] -> multi-core + double buffer
 * - totalLength = 2048
 * - Broadcast mode, double buffer: bufferCoeff=4
 * - ubFactor = FloorAlign(FloorDiv(262144/2, 4), 32) = FloorAlign(32768, 32) = 32768
 */
TEST_F(ComplexTiling, fp16_broadcast_large_1x64_32x64)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1, 64}, {1, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{32, 64}, {32, 64}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.totalLength, 2048);
    EXPECT_EQ(tilingData.blockFactor, 32);  // CeilDiv(2048, 64) = 32
    EXPECT_EQ(tilingInfo.blockNum, 64u);

    // Double buffer broadcast with UB preload: realBufElems=64, imagBufElems=2048
    // preloadBytes=4224, remainBytes=257920, /2=128960, FloorDiv(128960,4)=32240
    // FloorAlign(32240, 32) = 32224
    EXPECT_EQ(tilingData.ubFactor, 32224);
}

/**
 * Test case 26: 8D max dimension [1,1,1,1,1,1,1,2] fp32 (same shape, no broadcast)
 * - Tests COMPLEX_MAX_DIM = 8 boundary
 * - totalLength = 2
 */
TEST_F(ComplexTiling, max_dim_8d_same_shape_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.totalLength, 2);
    EXPECT_EQ(tilingData.broadcastMode, 0u);
    EXPECT_EQ(tilingData.blockFactor, 1);
    EXPECT_GT(tilingData.ubFactor, 0);
}

// =====================================================================================
// Large broadcast tests - preloadMode=0 (on-demand) path
// =====================================================================================

/**
 * Test case 27: Large broadcast triggering on-demand mode (preloadMode=0)
 * real: [128, 256, 64] = 2097152 elements, imag: [128, 1, 1] = 128 elements
 * preloadBytes for fp32: (ceil(2097152*4,32)/32*32 + ceil(128*4,32)/32*32) = ~8.39MB
 * This is >> ubSize/2 (131072 bytes), so preloadMode should be 0
 *
 * On-demand UB layout: onDemandCoeff = 6
 * ubFactor = FloorAlign(FloorDiv(262144/4, 6), 8) = FloorAlign(10922, 8) = 10920
 */
TEST_F(ComplexTiling, broadcast_large_ondemand_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{128, 256, 64}, {128, 256, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [128,256,64]
            {{{128, 1, 1}, {128, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},        // imag: [128,1,1]
        },
        {
            {{{128, 256, 64}, {128, 256, 64}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.dimNum, 3u);
    EXPECT_EQ(tilingData.outShape[0], 128);
    EXPECT_EQ(tilingData.outShape[1], 256);
    EXPECT_EQ(tilingData.outShape[2], 64);
    EXPECT_EQ(tilingData.totalLength, 2097152);

    // Input sizes
    EXPECT_EQ(tilingData.realInputSize, 2097152);
    EXPECT_EQ(tilingData.imagInputSize, 128);

    // preloadBytes = (ceil(2097152*4,32)/32*32 + ceil(128*4,32)/32*32) ~= 8388608 + 512 = 8389120
    // 8389120 > 262144/2 = 131072, so preloadMode must be 0
    EXPECT_EQ(tilingData.preloadMode, 0u);

    // On-demand: onDemandCoeff = 6 (outBufCoeff=4 + 2 for realTmp+imagTmp)
    // On-demand: ubFactor from actual tiling calculation
    EXPECT_EQ(tilingData.ubFactor, 10912);

    // Multi-core: blockFactor = CeilDiv(2097152, 64) = 32768
    EXPECT_EQ(tilingData.blockFactor, 32768);
    EXPECT_EQ(tilingInfo.blockNum, 64u);
}

/**
 * Test case 28: Large broadcast on-demand mode for fp16
 * real: [128, 256, 64] = 2097152 elements (fp16: 2 bytes each = 4MB)
 * imag: [] = 1 element (scalar)
 * preloadBytes for fp16: ~4194304 >> ubSize/2 = 131072, so preloadMode=0
 *
 * On-demand: onDemandCoeff = 6
 * ubFactor = FloorAlign(FloorDiv(262144/2, 6), 32) = FloorAlign(21845, 32) = 21824
 */
TEST_F(ComplexTiling, broadcast_large_ondemand_scalar_imag_fp16)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{128, 256, 64}, {128, 256, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},  // real: [128,256,64]
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},                            // imag: scalar []
        },
        {
            {{{128, 256, 64}, {128, 256, 64}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.totalLength, 2097152);
    EXPECT_EQ(tilingData.realInputSize, 2097152);
    EXPECT_EQ(tilingData.imagInputSize, 1);

    // preloadMode must be 0 (on-demand) due to large real input
    EXPECT_EQ(tilingData.preloadMode, 0u);

    // On-demand: onDemandCoeff = 6
    // ubFactor = FloorAlign(FloorDiv(262144/2, 6), 32) = FloorAlign(21845, 32) = 21824
    EXPECT_EQ(tilingData.ubFactor, 21824);
}

/**
 * Test case 29: Borderline case - inputs barely fit in preload mode
 * Real: [1024, 6] = 6144 elements, Imag: [1024, 1] = 1024 elements (fp32)
 * preloadBytes = (ceil(6144*4,32)/32*32 + ceil(1024*4,32)/32*32) = 24576 + 4096 = 28672
 * ubSize/2 = 131072.  28672 < 131072, so preloadMode=1
 */
TEST_F(ComplexTiling, broadcast_borderline_preload_fp32)
{
    struct ComplexCompileInfo {} compileInfo;
    gert::TilingContextPara tilingContextPara(
        "Complex",
        {
            {{{1024, 6}, {1024, 6}}, ge::DT_FLOAT, ge::FORMAT_ND},  // real: [1024,6]
            {{{1024, 1}, {1024, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},  // imag: [1024,1]
        },
        {
            {{{1024, 6}, {1024, 6}}, ge::DT_COMPLEX64, ge::FORMAT_ND},
        },
        {/* no attrs */},
        &compileInfo,
        64,
        262144,
        4096);

    TilingInfo tilingInfo;
    ComplexTilingData tilingData;
    ASSERT_TRUE(RunTilingAndGetData(tilingContextPara, tilingInfo, tilingData));

    EXPECT_EQ(tilingData.broadcastMode, 1u);
    EXPECT_EQ(tilingData.totalLength, 6144);
    EXPECT_EQ(tilingData.realInputSize, 6144);
    EXPECT_EQ(tilingData.imagInputSize, 1024);

    // preloadBytes = 28672 < 131072, so preloadMode=1
    EXPECT_EQ(tilingData.preloadMode, 1u);
    EXPECT_GT(tilingData.ubFactor, 0);
}
