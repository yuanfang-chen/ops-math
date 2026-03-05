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
 * \file test_my_apply_adamw.cpp
 * \brief MyApplyAdamw 算子 UT 测试
 */

#include "../../../op_kernel/my_apply_adamw.cpp"  
#include "my_apply_adamw_tiling.h"
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>  
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

using namespace std;

class MyApplyAdamwTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "MyApplyAdamwTest SetUp" << endl;
        std::cout << "MyApplyAdamw UT Test Start" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./my_apply_adamw_data/");
    }
    static void TearDownTestCase()
    {
        cout << "MyApplyAdamwTest TearDown" << endl;
    }
private:
    const static std::string dataPath;
};

const std::string MyApplyAdamwTest::dataPath = "../../../../math/my_apply_adamw/tests/ut/op_kernel/my_apply_adamw_data";

/**
 * 测试用例：FP32 基础功能验证
 * Shape: [32, 4, 4, 4] = 2048 元素
 * 参数：lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=1e-2, step=100
 */
TEST_F(MyApplyAdamwTest, test_fp32_basic)
{
    // Shape 配置
    const int64_t totalElements = 32 * 4 * 4 * 4;  // 2048
    const std::string shapeStr = "(32, 4, 4, 4)";
    const std::string dtype = "float32";
    
    // 内存大小计算
    size_t tensorByteSize = totalElements * sizeof(float);
    size_t totalInputSize = tensorByteSize * 4;  // 4个输入张量
    size_t totalOutputSize = tensorByteSize * 3;  // 3个输出张量
    size_t tiling_data_size = sizeof(MyApplyAdamwTilingData);
    
    // 生成测试数据
    string genCmd = "cd ./my_apply_adamw_data/ && python3 gen_data.py '" + shapeStr + "' '" + dtype + "'";
    system(genCmd.c_str());
    
    // 分配内存
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(totalInputSize);
    uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(totalOutputSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    
    // 读取输入数据
    std::string inputFile = "./my_apply_adamw_data/" + dtype + "_input_my_apply_adamw.bin";
    ReadFile(inputFile, totalInputSize, inputGM, totalInputSize);
    
    // 设置 Tiling 参数
    MyApplyAdamwTilingData* tilingData = reinterpret_cast<MyApplyAdamwTilingData*>(tiling);
    tilingData->totalNum = totalElements;
    tilingData->blockFactor = 128;  // 每核处理128个元素，numBlocks=16
    tilingData->ubFactor = 128;     // UB每次处理128个元素
    tilingData->lr = 1e-3f;
    tilingData->beta1 = 0.9f;
    tilingData->beta2 = 0.999f;
    tilingData->eps = 1e-8f;
    tilingData->wd = 1e-2f;
    
    // 计算偏差修正系数
    int64_t step = 100;
    float biasCorrection1 = 1.0f - std::pow(0.9f, step);
    float biasCorrection2 = 1.0f - std::pow(0.999f, step);
    tilingData->stepSize = 1e-3f / biasCorrection1;
    tilingData->invBiasCorrection1 = 1.0f / biasCorrection1;
    tilingData->invBiasCorrection2 = 1.0f / biasCorrection2;
    
    // 设置 TilingKey（FP32 模式）
    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    // 计算 BlockDim
    uint32_t numBlocks = (totalElements + tilingData->blockFactor - 1) / tilingData->blockFactor;
    
    // 执行 Kernel
    // 输入：var, grad, exp_avg, exp_avg_sq
    // 输出：var_out, exp_avg_out, exp_avg_sq_out
    ICPU_RUN_KF(my_apply_adamw<0>,
        numBlocks,
        inputGM,                              // var
        inputGM + tensorByteSize,             // grad
        inputGM + tensorByteSize * 2,         // exp_avg
        inputGM + tensorByteSize * 3,         // exp_avg_sq
        outputGM,                             // var_out
        outputGM + tensorByteSize,            // exp_avg_out
        outputGM + tensorByteSize * 2,        // exp_avg_sq_out
        workspace,
        tiling);
    
    // 保存输出数据
    std::string outputFile = "./my_apply_adamw_data/" + dtype + "_output_my_apply_adamw.bin";
    WriteFile(outputFile, outputGM, totalOutputSize);
    
    // 比较结果
    string compareCmd = "cd ./my_apply_adamw_data/ && python3 compare_data.py '" + dtype + "' '" + shapeStr + "'";
    int ret = system(compareCmd.c_str());
    
    // 释放资源
    AscendC::GmFree(inputGM);
    AscendC::GmFree(outputGM);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    
    // 验证结果
    EXPECT_EQ(ret, 0) << "Data comparison failed";
}

/**
 * 测试用例：FP16 基础功能验证
 * Shape: [16, 4, 4, 4] = 1024 元素
 * 参数：lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=1e-2, step=100
 */
TEST_F(MyApplyAdamwTest, test_fp16_basic)
{
    // Shape 配置
    const int64_t totalElements = 16 * 4 * 4 * 4;  // 1024
    const std::string shapeStr = "(16, 4, 4, 4)";
    const std::string dtype = "float16";
    
    // 内存大小计算
    size_t tensorByteSize = totalElements * sizeof(half);  // FP16 = 2 bytes
    size_t totalInputSize = tensorByteSize * 4;
    size_t totalOutputSize = tensorByteSize * 3;
    size_t tiling_data_size = sizeof(MyApplyAdamwTilingData);
    
    // 生成测试数据
    string genCmd = "cd ./my_apply_adamw_data/ && python3 gen_data.py '" + shapeStr + "' '" + dtype + "'";
    system(genCmd.c_str());
    
    // 分配内存
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(totalInputSize);
    uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(totalOutputSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    
    // 读取输入数据
    std::string inputFile = "./my_apply_adamw_data/" + dtype + "_input_my_apply_adamw.bin";
    ReadFile(inputFile, totalInputSize, inputGM, totalInputSize);
    
    // 设置 Tiling 参数
    MyApplyAdamwTilingData* tilingData = reinterpret_cast<MyApplyAdamwTilingData*>(tiling);
    tilingData->totalNum = totalElements;
    tilingData->blockFactor = 64;  // numBlocks=16
    tilingData->ubFactor = 64;
    tilingData->lr = 1e-3f;
    tilingData->beta1 = 0.9f;
    tilingData->beta2 = 0.999f;
    tilingData->eps = 1e-8f;
    tilingData->wd = 1e-2f;
    
    // 计算偏差修正系数
    int64_t step = 100;
    float biasCorrection1 = 1.0f - std::pow(0.9f, step);
    float biasCorrection2 = 1.0f - std::pow(0.999f, step);
    tilingData->stepSize = 1e-3f / biasCorrection1;
    tilingData->invBiasCorrection1 = 1.0f / biasCorrection1;
    tilingData->invBiasCorrection2 = 1.0f / biasCorrection2;
    
    // 设置 TilingKey（FP16 模式）
    ICPU_SET_TILING_KEY(1);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t numBlocks = (totalElements + tilingData->blockFactor - 1) / tilingData->blockFactor;
    
    // 执行 Kernel
    ICPU_RUN_KF(my_apply_adamw<1>,
        numBlocks,
        inputGM,
        inputGM + tensorByteSize,
        inputGM + tensorByteSize * 2,
        inputGM + tensorByteSize * 3,
        outputGM,
        outputGM + tensorByteSize,
        outputGM + tensorByteSize * 2,
        workspace,
        tiling);
    
    // 保存输出数据
    std::string outputFile = "./my_apply_adamw_data/" + dtype + "_output_my_apply_adamw.bin";
    WriteFile(outputFile, outputGM, totalOutputSize);
    
    // 比较结果
    string compareCmd = "cd ./my_apply_adamw_data/ && python3 compare_data.py '" + dtype + "' '" + shapeStr + "'";
    int ret = system(compareCmd.c_str());
    
    // 释放资源
    AscendC::GmFree(inputGM);
    AscendC::GmFree(outputGM);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    
    EXPECT_EQ(ret, 0) << "Data comparison failed";
}

/**
 * 测试用例：BF16 基础功能验证
 * Shape: [8, 4, 4, 4] = 512 元素
 * 参数：lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, wd=1e-2, step=100
 */
TEST_F(MyApplyAdamwTest, test_bf16_basic)
{
    // Shape 配置
    const int64_t totalElements = 8 * 4 * 4 * 4;  // 512
    const std::string shapeStr = "(8, 4, 4, 4)";
    const std::string dtype = "bfloat16";
    
    // 内存大小计算（BF16 使用 2 bytes）
    size_t tensorByteSize = totalElements * 2;
    size_t totalInputSize = tensorByteSize * 4;
    size_t totalOutputSize = tensorByteSize * 3;
    size_t tiling_data_size = sizeof(MyApplyAdamwTilingData);
    
    // 生成测试数据
    string genCmd = "cd ./my_apply_adamw_data/ && python3 gen_data.py '" + shapeStr + "' '" + dtype + "'";
    system(genCmd.c_str());
    
    // 分配内存
    uint8_t* inputGM = (uint8_t*)AscendC::GmAlloc(totalInputSize);
    uint8_t* outputGM = (uint8_t*)AscendC::GmAlloc(totalOutputSize);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(32);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    
    // 读取输入数据
    std::string inputFile = "./my_apply_adamw_data/" + dtype + "_input_my_apply_adamw.bin";
    ReadFile(inputFile, totalInputSize, inputGM, totalInputSize);
    
    // 设置 Tiling 参数
    MyApplyAdamwTilingData* tilingData = reinterpret_cast<MyApplyAdamwTilingData*>(tiling);
    tilingData->totalNum = totalElements;
    tilingData->blockFactor = 32;  // numBlocks=16
    tilingData->ubFactor = 32;
    tilingData->lr = 1e-3f;
    tilingData->beta1 = 0.9f;
    tilingData->beta2 = 0.999f;
    tilingData->eps = 1e-8f;
    tilingData->wd = 1e-2f;
    
    // 计算偏差修正系数
    int64_t step = 100;
    float biasCorrection1 = 1.0f - std::pow(0.9f, step);
    float biasCorrection2 = 1.0f - std::pow(0.999f, step);
    tilingData->stepSize = 1e-3f / biasCorrection1;
    tilingData->invBiasCorrection1 = 1.0f / biasCorrection1;
    tilingData->invBiasCorrection2 = 1.0f / biasCorrection2;
    
    // 设置 TilingKey（BF16 模式）
    ICPU_SET_TILING_KEY(2);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    uint32_t numBlocks = (totalElements + tilingData->blockFactor - 1) / tilingData->blockFactor;
    
    // 执行 Kernel
    ICPU_RUN_KF(my_apply_adamw<2>,
        numBlocks,
        inputGM,
        inputGM + tensorByteSize,
        inputGM + tensorByteSize * 2,
        inputGM + tensorByteSize * 3,
        outputGM,
        outputGM + tensorByteSize,
        outputGM + tensorByteSize * 2,
        workspace,
        tiling);
    
    // 保存输出数据
    std::string outputFile = "./my_apply_adamw_data/" + dtype + "_output_my_apply_adamw.bin";
    WriteFile(outputFile, outputGM, totalOutputSize);
    
    // 比较结果
    string compareCmd = "cd ./my_apply_adamw_data/ && python3 compare_data.py '" + dtype + "' '" + shapeStr + "'";
    int ret = system(compareCmd.c_str());
    
    // 释放资源
    AscendC::GmFree(inputGM);
    AscendC::GmFree(outputGM);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    
    EXPECT_EQ(ret, 0) << "Data comparison failed";
}
