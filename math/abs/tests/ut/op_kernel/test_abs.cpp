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
 * \file test_abs.cpp
 * \brief
 */

#include "../../../op_kernel/abs.cpp"
#include "../../../op_kernel/abs_tiling_data.h"
#include "../../../op_kernel/abs_tiling_key.h"
#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "data_utils.h"

using namespace std;

template <typename T>
inline T CeilAlign(T a, T b)
{
    return (a + b - 1) / b * b;
}

class AbsTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "abs_test SetUp" << std::endl;
    }
    static void TearDownTestCase()
    {
        std::cout << "abs_test TearDown" << std::endl;
    }
};

// 测试float类型
TEST_F(AbsTest, test_case_float_1)
{
    uint32_t blockDim = 8;
    uint32_t dataCount = 32 * 4 * 4 * 4;
    size_t inputByteSize = dataCount * sizeof(float);
    size_t outputByteSize = dataCount * sizeof(float);
    
    // 分配内存
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AbsTilingData));

    // 初始化输入数据（包含正数和负数）
    float* xData = reinterpret_cast<float*>(x);
    for (uint32_t i = 0; i < dataCount; i++) {
        xData[i] = static_cast<float>((i % 10) - 5); // -5到4的循环
    }

    // 设置tiling数据
    AbsTilingData* tilingData = reinterpret_cast<AbsTilingData*>(tiling);
    tilingData->totalLength = dataCount;
    tilingData->tileNum = 8;

    ICPU_SET_TILING_KEY(ABS_TPL_SCH_MODE_FLOAT);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    auto func = abs<ABS_TPL_SCH_MODE_FLOAT>;
    ICPU_RUN_KF(func, blockDim, x, y, workspace, (uint8_t*)(tilingData));

    // 验证结果
    float* yData = reinterpret_cast<float*>(y);
    for (uint32_t i = 0; i < dataCount; i++) {
        float expected = std::abs(xData[i]);
        EXPECT_NEAR(yData[i], expected, 1e-5) << "Mismatch at index " << i;
    }

    // 释放资源
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 测试float16类型
TEST_F(AbsTest, test_case_float16_1)
{
    uint32_t blockDim = 8;
    uint32_t dataCount = 32 * 4 * 4 * 4;
    size_t inputByteSize = dataCount * sizeof(half);
    size_t outputByteSize = dataCount * sizeof(half);
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AbsTilingData));

    half* xData = reinterpret_cast<half*>(x);
    for (uint32_t i = 0; i < dataCount; i++) {
        xData[i] = static_cast<half>((i % 10) - 5);
    }

    AbsTilingData* tilingData = reinterpret_cast<AbsTilingData*>(tiling);
    tilingData->totalLength = dataCount;
    tilingData->tileNum = 8;

    ICPU_SET_TILING_KEY(ABS_TPL_SCH_MODE_FLOAT16);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    auto func = abs<ABS_TPL_SCH_MODE_FLOAT16>;
    ICPU_RUN_KF(func, blockDim, x, y, workspace, (uint8_t*)(tilingData));

    half* yData = reinterpret_cast<half*>(y);
    for (uint32_t i = 0; i < dataCount; i++) {
        float expected = std::abs(static_cast<float>(xData[i]));
        EXPECT_NEAR(static_cast<float>(yData[i]), expected, 1e-3) << "Mismatch at index " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 测试int32类型
TEST_F(AbsTest, test_case_int32_1)
{
    uint32_t blockDim = 8;
    uint32_t dataCount = 32 * 4 * 4 * 4;
    size_t inputByteSize = dataCount * sizeof(int32_t);
    size_t outputByteSize = dataCount * sizeof(int32_t);
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AbsTilingData));

    int32_t* xData = reinterpret_cast<int32_t*>(x);
    for (uint32_t i = 0; i < dataCount; i++) {
        xData[i] = static_cast<int32_t>((i % 10) - 5);
    }

    AbsTilingData* tilingData = reinterpret_cast<AbsTilingData*>(tiling);
    tilingData->totalLength = dataCount;
    tilingData->tileNum = 8;

    ICPU_SET_TILING_KEY(ABS_TPL_SCH_MODE_INT32);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    auto func = abs<ABS_TPL_SCH_MODE_INT32>;
    ICPU_RUN_KF(func, blockDim, x, y, workspace, (uint8_t*)(tilingData));

    int32_t* yData = reinterpret_cast<int32_t*>(y);
    for (uint32_t i = 0; i < dataCount; i++) {
        int32_t expected = std::abs(xData[i]);
        EXPECT_EQ(yData[i], expected) << "Mismatch at index " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// 测试int64类型
TEST_F(AbsTest, test_case_int64_1)
{
    uint32_t blockDim = 8;
    uint32_t dataCount = 32 * 4 * 4 * 4;
    size_t inputByteSize = dataCount * sizeof(int64_t);
    size_t outputByteSize = dataCount * sizeof(int64_t);
    
    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(AbsTilingData));

    int64_t* xData = reinterpret_cast<int64_t*>(x);
    for (uint32_t i = 0; i < dataCount; i++) {
        xData[i] = static_cast<int64_t>((i % 10) - 5);
    }

    AbsTilingData* tilingData = reinterpret_cast<AbsTilingData*>(tiling);
    tilingData->totalLength = dataCount;
    tilingData->tileNum = 8;

    ICPU_SET_TILING_KEY(ABS_TPL_SCH_MODE_INT64);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    
    auto func = abs<ABS_TPL_SCH_MODE_INT64>;
    ICPU_RUN_KF(func, blockDim, x, y, workspace, (uint8_t*)(tilingData));

    int64_t* yData = reinterpret_cast<int64_t*>(y);
    for (uint32_t i = 0; i < dataCount; i++) {
        int64_t expected = std::abs(xData[i]);
        EXPECT_EQ(yData[i], expected) << "Mismatch at index " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

