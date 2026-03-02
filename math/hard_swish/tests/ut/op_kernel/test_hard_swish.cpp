/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "../../../op_kernel/arch32/hard_swish_tiling_struct.h"

using namespace std;

extern "C" __global__ __aicore__ void hard_swish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class hard_swish_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "hard_swish_test SetUp" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "hard_swish_test TearDown" << endl;
    }
};

float HardSwishReference(float x)
{
    return x * std::max(0.0f, std::min(6.0f, x + 3.0f)) / 6.0f;
}

int64_t GetShapeSize(const std::vector<int64_t>& shape) {
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

TEST_F(hard_swish_test, test_fp32_basic)
{
    uint64_t tilingKey = 0;
    uint32_t numBlocks = 1;
    std::vector<int64_t> x_shape = {20};
    
    size_t inputSize = GetShapeSize(x_shape) * sizeof(float);
    size_t outputSize = inputSize;
    size_t workspaceSize = 16 * 1024;
    size_t tilingSize = sizeof(HardSwishTilingData);

    float *x = (float *)AscendC::GmAlloc(inputSize);
    float *y = (float *)AscendC::GmAlloc(outputSize);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);

    // 初始化输入数据: -5.0 到 4.5
    for (int i = 0; i < 20; i++) {
        x[i] = static_cast<float>(i - 10) * 0.5f;
    }

    // 设置 tiling data
    HardSwishTilingData *tilingData = reinterpret_cast<HardSwishTilingData *>(tiling);
    tilingData->totalLength = 20;
    tilingData->blockDim = 1;
    tilingData->tileNum = 1;
    tilingData->tileDataNum = 20;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(hard_swish, numBlocks, x, y, workspace, tiling);

    // 验证结果
    float maxError = 0.0f;
    int errorCount = 0;
    cout << "\n=== FP32 Precision Test ===" << endl;
    
    for (int i = 0; i < 20; i++) {
        float expected = HardSwishReference(x[i]);
        float actual = y[i];
        float error = fabs(actual - expected);
        
        if (error > maxError) maxError = error;
        if (error > 0.001) errorCount++;
        
        if (i < 10) {
            cout << "x[" << i << "]=" << x[i] << ", actual=" << actual 
                 << ", expected=" << expected << ", error=" << error << endl;
        }
    }
    
    cout << "\nMax error: " << maxError << endl;
    cout << "Error count (error > 0.001): " << errorCount << endl;
    
    EXPECT_LT(maxError, 0.001f) << "Max error exceeds threshold";
    EXPECT_EQ(errorCount, 0) << "Found errors exceeding threshold";

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST_F(hard_swish_test, test_fp32_large)
{
    uint64_t tilingKey = 0;
    uint32_t numBlocks = 1;
    std::vector<int64_t> x_shape = {1024};
    
    size_t inputSize = GetShapeSize(x_shape) * sizeof(float);
    size_t outputSize = inputSize;
    size_t workspaceSize = 16 * 1024;
    size_t tilingSize = sizeof(HardSwishTilingData);

    float *x = (float *)AscendC::GmAlloc(inputSize);
    float *y = (float *)AscendC::GmAlloc(outputSize);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(workspaceSize);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tilingSize);

    // 初始化输入数据
    for (size_t i = 0; i < 1024; i++) {
        x[i] = static_cast<float>(i % 20 - 10) * 0.5f;
    }

    // 设置 tiling data
    HardSwishTilingData *tilingData = reinterpret_cast<HardSwishTilingData *>(tiling);
    tilingData->totalLength = 1024;
    tilingData->blockDim = 1;
    tilingData->tileNum = 1;
    tilingData->tileDataNum = 1024;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(hard_swish, numBlocks, x, y, workspace, tiling);

    // 验证结果
    float maxError = 0.0f;
    int errorCount = 0;
    
    for (size_t i = 0; i < 1024; i++) {
        float expected = HardSwishReference(x[i]);
        float actual = y[i];
        float error = fabs(actual - expected);
        
        if (error > maxError) maxError = error;
        if (error > 0.001) errorCount++;
    }
    
    cout << "Large tensor test (1024 elements): max error=" << maxError << ", error count=" << errorCount << endl;
    
    EXPECT_LT(maxError, 0.001f) << "Max error exceeds threshold";
    EXPECT_EQ(errorCount, 0) << "Found errors exceeding threshold";

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
