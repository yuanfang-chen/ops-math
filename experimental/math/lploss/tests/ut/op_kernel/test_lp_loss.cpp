#include "tikicpulib.h"
#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <cstring>

#include "../../../op_kernel/lp_loss_tiling_data.h"

// [CPU仿真补丁] 
#ifndef GET_TILING_DATA
#define GET_TILING_DATA(tiling_data, tiling_arg)           \
    optiling::LpLossTilingData tiling_data;                \
    if (tiling_arg != nullptr) {                           \
        uint8_t* _ptr = (uint8_t*)tiling_arg;              \
        memcpy(&tiling_data, _ptr, sizeof(optiling::LpLossTilingData)); \
    }
#endif

#include "../../../op_kernel/lp_loss.cpp"

using namespace AscendC;
using namespace optiling;

class LpLossTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(LpLossTest, Process) {
    uint32_t totalNum = 128; 
    uint32_t totalSize = totalNum * sizeof(float);
    
    LpLossTilingData tilingData;
    tilingData.set_totalNum(totalNum);
    tilingData.set_coreNum(1); 
    tilingData.set_finalBigTileNum(1);
    tilingData.set_tileDataNum(totalNum);
    tilingData.set_smallCoreDataNum(totalNum);
    tilingData.set_bigCoreDataNum(totalNum);
    tilingData.set_finalSmallTileNum(0);
    tilingData.set_smallTailDataNum(0);
    tilingData.set_bigTailDataNum(0);
    tilingData.set_tailBlockNum(0);

    uint8_t* tilingDevice = (uint8_t*)AscendC::GmAlloc(tilingData.GetDataSize());
    tilingData.SaveToBuffer(tilingDevice, tilingData.GetDataSize());

    uint8_t* predict = (uint8_t*)AscendC::GmAlloc(totalSize);
    uint8_t* label = (uint8_t*)AscendC::GmAlloc(totalSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(totalSize); 
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024); 

    float* hostPredict = new float[totalNum];
    float* hostLabel = new float[totalNum];
    for(uint32_t i=0; i<totalNum; i++) {
        hostPredict[i] = 2.0f;
        hostLabel[i] = 1.0f; 
    }
    
    std::memcpy(predict, hostPredict, totalSize);
    std::memcpy(label, hostLabel, totalSize);

    ICPU_RUN_KF(lp_loss, 1, predict, label, y, workspace, tilingDevice);

    float* hostY = new float[totalNum];
    std::memcpy(hostY, y, sizeof(float) * totalNum);

    printf("[INFO] Input Size: %d, Result[0]: %f\n", totalNum, hostY[0]);
    EXPECT_NEAR(hostY[0], 1.0f, 0.001f);

    AscendC::GmFree((void*)predict);
    AscendC::GmFree((void*)label);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tilingDevice);
    delete[] hostPredict;
    delete[] hostLabel;
    delete[] hostY;
}