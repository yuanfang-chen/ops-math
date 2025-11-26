/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_sqrt.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"
#include "../../../op_kernel/sqrt.cpp"

using namespace std;
extern "C" __global__ __aicore__ void sqrt(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
class SqrtTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "sqrt_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./sqrt_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "sqrt_test TearDown" << std::endl;
    }

private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string SqrtTest::rootPath = "../../../../";
const std::string SqrtTest::dataPath = rootPath + "math/sqrt/tests/ut/op_kernel/sqrt_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    return (a + b - 1) / b * b;
}

TEST_F(SqrtTest, test_case_float16_1)
{
    system("cd ./sqrt_data/ && python3 gen_data.py '(128, 64)' 'float16'");
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(half);
    std::string fileName = "./sqrt_data/float16_input_t_sqrt.bin";
    ;
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, x, inputByteSize);
    size_t outputByteSize = dataCount * sizeof(half);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SqrtTilingData));

    SqrtTilingData* tilingData = reinterpret_cast<SqrtTilingData*>(tiling);

    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 8208;
    tilingData->tileDataNum = 16352;
    tilingData->smallTailDataNum = 8192;
    tilingData->bigTailDataNum = 8208;
    tilingData->finalSmallTileNum = 1;
    tilingData->finalBigTileNum = 1;
    tilingData->tailBlockNum = 0;
    
    ICPU_SET_TILING_KEY(0);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t schMode = 0;
    // auto func = sqrt<schMode>;
    ICPU_RUN_KF(sqrt, 1, x, y, workspace, (uint8_t*)(tilingData));

    fileName = "./sqrt_data/float16_output_t_sqrt.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./sqrt_data/ && python3 compare_data.py 'float16'");
}

TEST_F(SqrtTest, test_case_float32_1)
{
    system("cd ./sqrt_data/ && python3 gen_data.py '(256, 33)' 'float32'");
    uint32_t dataCount = 256 * 33;
    size_t inputByteSize = dataCount * sizeof(float);
    std::string fileName = "./sqrt_data/float32_input_t_sqrt.bin";
    ;
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    ReadFile(fileName, inputByteSize, x, inputByteSize);
    size_t outputByteSize = dataCount * sizeof(float);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(SqrtTilingData));

    SqrtTilingData* tilingData = reinterpret_cast<SqrtTilingData*>(tiling);

    tilingData->smallCoreDataNum = 8192;
    tilingData->bigCoreDataNum = 8200;
    tilingData->tileDataNum = 12272;
    tilingData->smallTailDataNum = 8192;
    tilingData->bigTailDataNum = 8200;
    tilingData->finalSmallTileNum = 1;
    tilingData->finalBigTileNum = 1;
    tilingData->tailBlockNum = 0;

    ICPU_SET_TILING_KEY(0);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    uint32_t schMode = 0;
    // auto func = sqrt<schMode>;
    ICPU_RUN_KF(sqrt, 1, x, y, workspace, (uint8_t*)(tilingData));

    fileName = "./sqrt_data/float32_output_t_sqrt.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./sqrt_data/ && python3 compare_data.py 'float32'");
}
