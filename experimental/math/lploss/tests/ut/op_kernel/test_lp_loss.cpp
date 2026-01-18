// 1. 系统与仿真库包含
#include "tikicpulib.h"

// 2. 算子相关包含
// 注意路径要正确指向你的 op_kernel
#include "../../../op_kernel/lp_loss_tiling_data.h"
// 使用 Unity Build 方式直接包含 .cpp 实现，方便测试 static 函数或内部类
#include "../../../op_kernel/lp_loss.cpp"

// 3. GTest 与标准库
#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <cstring>

using namespace AscendC;

class LpLossTest : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

TEST_F(LpLossTest, Process) {
    // 1. 准备 Tiling 数据
    // 确保这里的参数与你的算子逻辑匹配，避免除0或越界
    uint32_t totalNum = 128; // 使用较小的数据量方便调试
    uint32_t totalSize = totalNum * sizeof(float);
    
    LpLossTilingData tilingData;
    tilingData.set_totalNum(totalNum);
    // 简单的单核 Tiling 设置示例
    tilingData.set_coreNum(1); 
    tilingData.set_finalBigTileNum(1);
    tilingData.set_tileDataNum(totalNum); 
    // 其他 tiling 参数根据你的 impl 实现按需补充...

    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingData.GetDataSize());
    tilingData.SaveToBuffer(tiling, tilingData.GetDataSize());

    // 2. 申请 Global Memory (GM) 模拟内存
    uint8_t* predict = (uint8_t*)AscendC::GmAlloc(totalSize);
    uint8_t* label = (uint8_t*)AscendC::GmAlloc(totalSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(sizeof(float)); // 假设 reduction=mean，输出一个 float
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024); // 1MB workspace

    // 3. 构造输入数据
    float* hostPredict = new float[totalNum];
    float* hostLabel = new float[totalNum];
    
    // 构造测试用例：predict=2.0, label=1.0, p=1 => |2-1|^1 = 1.0
    for(uint32_t i=0; i<totalNum; i++) {
        hostPredict[i] = 2.0f;
        hostLabel[i] = 1.0f; 
    }

    // 拷贝数据到仿真 GM
    std::memcpy(predict, hostPredict, totalSize);
    std::memcpy(label, hostLabel, totalSize);

    // 4. 执行算子内核仿真
    // 这里的 1 代表 blockDim (核数)，对应单核测试
    ICPU_RUN_KF(MyLpLoss::KernelLpLoss, 1, predict, label, y, workspace, tiling);

    // 5. 验证结果
    float* hostY = new float[1];
    std::memcpy(hostY, y, sizeof(float));

    printf("[INFO] Input Size: %d, Result: %f\n", totalNum, hostY[0]);
    
    // 预期结果：如果是 Mean reduction，结果应该是 1.0
    EXPECT_NEAR(hostY[0], 1.0f, 0.001f);

    // 6. 释放资源
    AscendC::GmFree((void*)predict);
    AscendC::GmFree((void*)label);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
    delete[] hostPredict;
    delete[] hostLabel;
    delete[] hostY;
}