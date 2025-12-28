/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

// 包含算子实现，根据实际路径调整
#include "../../../op_kernel/tanh_grad.cpp"

using namespace std;

extern "C" __global__ __aicore__ void tanh_grad(GM_ADDR y, GM_ADDR dy, GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling);

class TanhGradTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "tanh_grad_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./tanh_grad_data/");
    }
    
    static void TearDownTestCase()
    {
        std::cout << "tanh_grad_test TearDown" << std::endl;
        // 清理数据目录
        system("rm -rf ./tanh_grad_data/");
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string TanhGradTest::rootPath = "../../../../";
const std::string TanhGradTest::dataPath = rootPath + "math/tanh_grad/tests/ut/op_kernel/tanh_grad_data";

template <typename T>
inline T CeilAlign(T a, T b)
{
    return (a + b - 1) / b * b;
}

// 浮点数比较的辅助函数
template <typename T>
bool CompareData(const T* output, const T* golden, size_t size, T rtol = 1e-3, T atol = 1e-5)
{
    for (size_t i = 0; i < size; ++i) {
        T diff = std::abs(output[i] - golden[i]);
        T max_val = std::max(std::abs(output[i]), std::abs(golden[i]));
        
        if (diff > atol + rtol * max_val) {
            std::cout << "Mismatch at index " << i << ": output=" << output[i] 
                      << ", golden=" << golden[i] << std::endl;
            return false;
        }
    }
    return true;
}

// 测试用例：float16类型
TEST_F(TanhGradTest, test_case_float16_1)
{
    uint32_t blockDim = 1;
    
    // 生成测试数据
    system("cd ./tanh_grad_data/ && python3 gen_data_tanh_grad.py '(128, 64)' 'float16'");
    
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(half);
    
    std::string y_fileName = "./tanh_grad_data/float16_input_y_tanh_grad.bin";
    std::string dy_fileName = "./tanh_grad_data/float16_input_dy_tanh_grad.bin";
    std::string golden_fileName = "./tanh_grad_data/float16_golden_dx_tanh_grad.bin";
    
    // 分配全局内存
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    
    // 读取输入数据
    ReadFile(y_fileName, inputByteSize, y, inputByteSize);
    ReadFile(dy_fileName, inputByteSize, dy, inputByteSize);
    
    // 分配输出内存
    size_t outputByteSize = dataCount * sizeof(half);
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    
    // 分配workspace和tiling内存
    size_t workspaceSize = 32 * 1024 * 1024; // 32MB
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TanhGradTilingData));
    
    // 设置tiling参数（需要根据实际计算调整）
    TanhGradTilingData* tilingData = reinterpret_cast<TanhGradTilingData*>(tiling);
    
    // 示例tiling参数，需要根据实际情况调整
    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 8208;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 1;
    tilingData->tileDataNum = 11760;
    tilingData->smallTailDataNum = 8192;
    tilingData->bigTailDataNum = 8208;
    tilingData->tailBlockNum = 0;
    
    // 设置内核模式并运行算子
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = tanh_grad<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, y, dy, dx, workspace, (uint8_t*)(tilingData));
    
    // 保存输出结果
    std::string output_fileName = "./tanh_grad_data/float16_output_dx_tanh_grad.bin";
    WriteFile(output_fileName, dx, outputByteSize);
    
    // 验证结果
    std::vector<half> golden(dataCount);
    std::vector<half> output(dataCount);
    
    ReadFile(golden_fileName, outputByteSize, (uint8_t*)golden.data(), outputByteSize);
    ReadFile(output_fileName, outputByteSize, (uint8_t*)output.data(), outputByteSize);
    
    bool isPassed = CompareData<half>(output.data(), golden.data(), dataCount, 
                                      static_cast<half>(1e-2), static_cast<half>(1e-3));
    
    EXPECT_TRUE(isPassed) << "TanhGrad float16 test failed!";
    
    // 释放内存
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)(dy));
    AscendC::GmFree((void*)(dx));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

// 测试用例：float32类型
TEST_F(TanhGradTest, test_case_float32_1)
{
    uint32_t blockDim = 1;
    
    // 生成测试数据
    system("cd ./tanh_grad_data/ && python3 gen_data_tanh_grad.py '(64, 32)' 'float32'");
    
    uint32_t dataCount = 64 * 32;
    size_t inputByteSize = dataCount * sizeof(float);
    
    std::string y_fileName = "./tanh_grad_data/float32_input_y_tanh_grad.bin";
    std::string dy_fileName = "./tanh_grad_data/float32_input_dy_tanh_grad.bin";
    std::string golden_fileName = "./tanh_grad_data/float32_golden_dx_tanh_grad.bin";
    
    // 分配全局内存
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* dy = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    
    // 读取输入数据
    ReadFile(y_fileName, inputByteSize, y, inputByteSize);
    ReadFile(dy_fileName, inputByteSize, dy, inputByteSize);
    
    // 分配输出内存
    size_t outputByteSize = dataCount * sizeof(float);
    uint8_t* dx = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    
    // 分配workspace和tiling内存
    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TanhGradTilingData));
    
    // 设置tiling参数
    TanhGradTilingData* tilingData = reinterpret_cast<TanhGradTilingData*>(tiling);
    
    // 根据float32类型调整tiling参数
    tilingData->smallCoreDataNum = 4096;
    tilingData->bigCoreDataNum = 4104;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 1;
    tilingData->tileDataNum = 5880;  // 减半，因为float32是float16的两倍大小
    tilingData->smallTailDataNum = 4096;
    tilingData->bigTailDataNum = 4104;
    tilingData->tailBlockNum = 0;
    
    // 运行算子
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = tanh_grad<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, y, dy, dx, workspace, (uint8_t*)(tilingData));
    
    // 保存输出结果
    std::string output_fileName = "./tanh_grad_data/float32_output_dx_tanh_grad.bin";
    WriteFile(output_fileName, dx, outputByteSize);
    
    // 验证结果
    std::vector<float> golden(dataCount);
    std::vector<float> output(dataCount);
    
    ReadFile(golden_fileName, outputByteSize, (uint8_t*)golden.data(), outputByteSize);
    ReadFile(output_fileName, outputByteSize, (uint8_t*)output.data(), outputByteSize);
    
    bool isPassed = CompareData<float>(output.data(), golden.data(), dataCount, 1e-5f, 1e-6f);
    
    EXPECT_TRUE(isPassed) << "TanhGrad float32 test failed!";
    
    // 释放内存
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)(dy));
    AscendC::GmFree((void*)(dx));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);
}

// 主函数
int main(int argc, char** argv)
{
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}