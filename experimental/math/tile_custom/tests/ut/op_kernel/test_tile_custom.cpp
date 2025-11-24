#include <cstdint>
#include <string>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

#include "../../../op_kernel/tile_custom_tiling_data.h"

using namespace std;

extern enum class TileTilingKey : uint32_t;
template <uint32_t schMode>
extern "C" __global__ __aicore__
void tile_custom(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class TileCustomTest : public testing::Test {
protected:
    static const std::string rootPath;
    static const std::string dataPath;

    static void SetUpTestCase()
    {
        std::cout << "TileCustomTest SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./tile_custom_data/");
    }

    static void TearDownTestCase()
    {
        std::cout << "TileCustomTest TearDown" << std::endl;
    }
};

const std::string TileCustomTest::rootPath = "../../../../";
const std::string TileCustomTest::dataPath =
    rootPath + "math/tile/tests/ut/op_kernel/tile_custom_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(TileCustomTest, test_case_fp16_nchw_1_3_8_8_m_1_1_2_2)
{
    system("cd ./tile_custom_data && python3 gen_data.py --shape 1 3 8 8 --multiples 1 1 2 2 --dtype float16");

    const int64_t n = 1, c = 3, h = 8, w = 8;
    const int64_t mN = 1, mC = 1, mH = 2, mW = 2;

    const int64_t totalIn  = n * c * h * w;
    const int64_t totalOut = n * mN * c * mC * h * mH * w * mW;
    const uint32_t blockDim = 8;

    size_t inputByteSize  = totalIn * sizeof(uint16_t);
    size_t outputByteSize = totalOut * sizeof(uint16_t);

    string fileName = "./tile_custom_data/input/input0.bin";
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, x, inputByteSize);

    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tilingBuf = (uint8_t*)AscendC::GmAlloc(sizeof(TileCustomTilingData));
    auto* tilingData = reinterpret_cast<TileCustomTilingData*>(tilingBuf);

    tilingData->totalIn  = totalIn;
    tilingData->totalOut = totalOut;
    tilingData->tileNum  = 8;
    tilingData->n  = n;
    tilingData->c  = c;
    tilingData->h  = h;
    tilingData->w  = w;
    tilingData->mN = mN;
    tilingData->mC = mC;
    tilingData->mH = mH;
    tilingData->mW = mW;

    ICPU_SET_TILING_KEY(static_cast<uint32_t>(TileTilingKey::TILING_KEY_EXAMPLE_FLOAT));
    AscendC::SetKernelMode(KernelMode::AIV_MODE);

    auto func = tile_custom<static_cast<uint32_t>(TileTilingKey::TILING_KEY_EXAMPLE_FLOAT)>;
    ICPU_RUN_KF(func, blockDim, x, y, workspace, (uint8_t*)(tilingData));

    fileName = "./tile_custom_data/output/output0.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tilingBuf);

    system("cd ./tile_custom_data && python3 compare_data.py float16");
}
