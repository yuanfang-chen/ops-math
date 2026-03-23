/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif

#include <cstdint>
#include <complex>
#include "../../../op_host/real_tiling.h"

using namespace std;

// Type aliases for complex types
using complex64 = std::complex<float>;  // 2 x float32 = 8 bytes
// complex32 is handled as int32_t (packed float16 pairs) in test_case_complex32

extern "C" __global__ __aicore__ void real(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class real_test : public testing::Test {
    protected:
        static void SetUpTestCase() {
            cout << "real_test SetUp\n" << endl;
        }
        static void TearDownTestCase() {
            cout << "real_test TearDown\n" << endl;
        }
};

// Test case for complex32 -> float16
TEST_F(real_test, test_case_complex32) {
    uint32_t totalLength = 8;

    // inputs
    size_t x_size = totalLength * sizeof(int32_t); // complex32 = 2 * float16 = 4 bytes
    size_t y_size = totalLength * sizeof(half);
    size_t tiling_data_size = sizeof(RealTilingData);

    uint8_t *x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t *y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;

    // Generate test data for complex32
    // complex32 format: [real0, imag0, real1, imag1, ...] as float16 pairs stored as int32
    std::vector<int32_t> input_data(totalLength);
    for (uint32_t i = 0; i < totalLength; i++) {
        // Pack two float16 values into one int32
        half real_val = static_cast<half>(i + 0.5f);
        half imag_val = static_cast<half>(i * 2.0f);
        uint16_t real_bits = *reinterpret_cast<uint16_t*>(&real_val);
        uint16_t imag_bits = *reinterpret_cast<uint16_t*>(&imag_val);
        input_data[i] = (static_cast<int32_t>(imag_bits) << 16) | real_bits;
    }

    errno_t ret = memcpy_s(x, x_size, input_data.data(), x_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for input data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    // Prepare tiling data with new structure
    RealTilingData tilingData;
    tilingData.totalCoreNum = 1;
    tilingData.totalUbSize = 262144;
    tilingData.totalLength = totalLength;
    tilingData.usedCoreNum = 1;
    tilingData.ubOneLoopNum = 8;
    tilingData.numOfPerCore = totalLength;
    tilingData.loopOfPerCore = 1;
    tilingData.perOfPerCore = totalLength;
    tilingData.tailOfPerCore = totalLength;
    tilingData.numOfTailCore = totalLength;
    tilingData.loopOfTailCore = 1;
    tilingData.perOfTailCore = totalLength;
    tilingData.tailOfTailCore = totalLength;
    tilingData.tilingKey = 1;

    ret = memcpy_s(tiling, tiling_data_size, &tilingData, tiling_data_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for tiling data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    auto real_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::real(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(1); // COMPLEX32_MODE
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(real_kernel, numBlocks, x, y, workspace, tiling);

    // Verify output
    std::vector<half> output_data(totalLength);
    ret = memcpy_s(output_data.data(), y_size, y, y_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for output data, ret=" << ret << std::endl;
    }

    std::cout << "Test complex32 -> float16:" << std::endl;
    for (uint32_t i = 0; i < totalLength; i++) {
        half expected = static_cast<half>(i + 0.5f);
        std::cout << "output[" << i << "] = " << static_cast<float>(output_data[i])
                  << ", expected = " << static_cast<float>(expected) << std::endl;
        // Allow small floating point error
        EXPECT_NEAR(static_cast<float>(output_data[i]), static_cast<float>(expected), 0.001f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test case for complex64 -> float
TEST_F(real_test, test_case_complex64) {
    uint32_t totalLength = 8;

    // inputs
    size_t x_size = totalLength * sizeof(complex64);
    size_t y_size = totalLength * sizeof(float);
    size_t tiling_data_size = sizeof(RealTilingData);

    uint8_t *x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t *y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;

    // Generate test data for complex64
    std::vector<complex64> input_data(totalLength);
    for (uint32_t i = 0; i < totalLength; i++) {
        input_data[i] = complex64(i + 0.5, i * 2.0);
    }

    errno_t ret = memcpy_s(x, x_size, input_data.data(), x_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for input data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    // Prepare tiling data with new structure
    RealTilingData tilingData;
    tilingData.totalCoreNum = 1;
    tilingData.totalUbSize = 262144;
    tilingData.totalLength = totalLength;
    tilingData.usedCoreNum = 1;
    tilingData.ubOneLoopNum = 8;
    tilingData.numOfPerCore = totalLength;
    tilingData.loopOfPerCore = 1;
    tilingData.perOfPerCore = totalLength;
    tilingData.tailOfPerCore = totalLength;
    tilingData.numOfTailCore = totalLength;
    tilingData.loopOfTailCore = 1;
    tilingData.perOfTailCore = totalLength;
    tilingData.tailOfTailCore = totalLength;
    tilingData.tilingKey = 2;

    ret = memcpy_s(tiling, tiling_data_size, &tilingData, tiling_data_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for tiling data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    auto real_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::real(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(2); // COMPLEX64_MODE
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(real_kernel, numBlocks, x, y, workspace, tiling);

    // Verify output
    std::vector<float> output_data(totalLength);
    ret = memcpy_s(output_data.data(), y_size, y, y_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for output data, ret=" << ret << std::endl;
    }

    std::cout << "Test complex64 -> float:" << std::endl;
    for (uint32_t i = 0; i < totalLength; i++) {
        float expected = std::real(input_data[i]);
        std::cout << "output[" << i << "] = " << output_data[i]
                  << ", expected = " << expected << std::endl;
        EXPECT_NEAR(output_data[i], expected, 0.001f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test case for float16 -> float16 (identity)
TEST_F(real_test, test_case_float16) {
    uint32_t totalLength = 8;

    // inputs
    size_t x_size = totalLength * sizeof(half);
    size_t y_size = totalLength * sizeof(half);
    size_t tiling_data_size = sizeof(RealTilingData);

    uint8_t *x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t *y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;

    // Generate test data for float16
    std::vector<half> input_data(totalLength);
    for (uint32_t i = 0; i < totalLength; i++) {
        input_data[i] = static_cast<half>(i + 0.5f);
    }

    errno_t ret = memcpy_s(x, x_size, input_data.data(), x_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for input data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    // Prepare tiling data with new structure
    RealTilingData tilingData;
    tilingData.totalCoreNum = 1;
    tilingData.totalUbSize = 262144;
    tilingData.totalLength = totalLength;
    tilingData.usedCoreNum = 1;
    tilingData.ubOneLoopNum = 8;
    tilingData.numOfPerCore = totalLength;
    tilingData.loopOfPerCore = 1;
    tilingData.perOfPerCore = totalLength;
    tilingData.tailOfPerCore = totalLength;
    tilingData.numOfTailCore = totalLength;
    tilingData.loopOfTailCore = 1;
    tilingData.perOfTailCore = totalLength;
    tilingData.tailOfTailCore = totalLength;
    tilingData.tilingKey = 4;

    ret = memcpy_s(tiling, tiling_data_size, &tilingData, tiling_data_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for tiling data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    auto real_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::real(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(4); // FLOAT16_MODE
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(real_kernel, numBlocks, x, y, workspace, tiling);

    // Verify output
    std::vector<half> output_data(totalLength);
    ret = memcpy_s(output_data.data(), y_size, y, y_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for output data, ret=" << ret << std::endl;
    }

    std::cout << "Test float16 -> float16 (identity):" << std::endl;
    for (uint32_t i = 0; i < totalLength; i++) {
        half expected = input_data[i];
        std::cout << "output[" << i << "] = " << static_cast<float>(output_data[i])
                  << ", expected = " << static_cast<float>(expected) << std::endl;
        EXPECT_NEAR(static_cast<float>(output_data[i]), static_cast<float>(expected), 0.001f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test case for float -> float (identity)
TEST_F(real_test, test_case_float) {
    uint32_t totalLength = 8;

    // inputs
    size_t x_size = totalLength * sizeof(float);
    size_t y_size = totalLength * sizeof(float);
    size_t tiling_data_size = sizeof(RealTilingData);

    uint8_t *x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t *y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;

    // Generate test data for float
    std::vector<float> input_data(totalLength);
    for (uint32_t i = 0; i < totalLength; i++) {
        input_data[i] = i + 0.5f;
    }

    errno_t ret = memcpy_s(x, x_size, input_data.data(), x_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for input data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    // Prepare tiling data with new structure
    RealTilingData tilingData;
    tilingData.totalCoreNum = 1;
    tilingData.totalUbSize = 262144;
    tilingData.totalLength = totalLength;
    tilingData.usedCoreNum = 1;
    tilingData.ubOneLoopNum = 8;
    tilingData.numOfPerCore = totalLength;
    tilingData.loopOfPerCore = 1;
    tilingData.perOfPerCore = totalLength;
    tilingData.tailOfPerCore = totalLength;
    tilingData.numOfTailCore = totalLength;
    tilingData.loopOfTailCore = 1;
    tilingData.perOfTailCore = totalLength;
    tilingData.tailOfTailCore = totalLength;
    tilingData.tilingKey = 5;

    ret = memcpy_s(tiling, tiling_data_size, &tilingData, tiling_data_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for tiling data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    auto real_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::real(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(5); // FLOAT_MODE
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(real_kernel, numBlocks, x, y, workspace, tiling);

    // Verify output
    std::vector<float> output_data(totalLength);
    ret = memcpy_s(output_data.data(), y_size, y, y_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for output data, ret=" << ret << std::endl;
    }

    std::cout << "Test float -> float (identity):" << std::endl;
    for (uint32_t i = 0; i < totalLength; i++) {
        float expected = input_data[i];
        std::cout << "output[" << i << "] = " << output_data[i]
                  << ", expected = " << expected << std::endl;
        EXPECT_NEAR(output_data[i], expected, 0.001f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// Test case with larger size (single core, but multiple loops)
TEST_F(real_test, test_case_large_complex64) {
    uint32_t totalLength = 1024;

    // inputs
    size_t x_size = totalLength * sizeof(complex64);
    size_t y_size = totalLength * sizeof(float);
    size_t tiling_data_size = sizeof(RealTilingData);

    uint8_t *x = (uint8_t*)AscendC::GmAlloc(x_size);
    uint8_t *y = (uint8_t*)AscendC::GmAlloc(y_size);
    uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(1024 * 16 * 1024);
    uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
    uint32_t numBlocks = 1;

    // Generate test data
    std::vector<complex64> input_data(totalLength);
    for (uint32_t i = 0; i < totalLength; i++) {
        input_data[i] = complex64(i * 0.1, i * 0.2);
    }

    errno_t ret = memcpy_s(x, x_size, input_data.data(), x_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for input data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    // Prepare tiling data for single core with multiple loops
    // totalLength=1024, ubOneLoopNum=512 (2 loops)
    RealTilingData tilingData;
    tilingData.totalCoreNum = 8;
    tilingData.totalUbSize = 262144;
    tilingData.totalLength = totalLength;
    tilingData.usedCoreNum = 1;  // Single core
    tilingData.ubOneLoopNum = 512;  // UB handles 512 per loop
    tilingData.numOfPerCore = 1024;  // Core processes all 1024
    tilingData.loopOfPerCore = 2;  // 2 loops needed
    tilingData.perOfPerCore = 512;  // First loop: 512
    tilingData.tailOfPerCore = 512;  // Second loop: 512
    tilingData.numOfTailCore = 1024;  // Tail core is same as only core
    tilingData.loopOfTailCore = 2;
    tilingData.perOfTailCore = 512;
    tilingData.tailOfTailCore = 512;
    tilingData.tilingKey = 2;

    ret = memcpy_s(tiling, tiling_data_size, &tilingData, tiling_data_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for tiling data, ret=" << ret << std::endl;
        AscendC::GmFree(x);
        AscendC::GmFree(y);
        AscendC::GmFree(workspace);
        AscendC::GmFree(tiling);
        return;
    }

    auto real_kernel = [](GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::real(x, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(2); // COMPLEX64_MODE
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(real_kernel, numBlocks, x, y, workspace, tiling);

    // Verify some samples
    std::vector<float> output_data(totalLength);
    ret = memcpy_s(output_data.data(), y_size, y, y_size);
    if (ret != EOK) {
        std::cout << "memcpy_s failed for output data, ret=" << ret << std::endl;
    }

    std::cout << "Test large complex64 -> float (1024 elements):" << std::endl;
    for (uint32_t i = 0; i < 10; i++) {
        float expected = std::real(input_data[i]);
        std::cout << "output[" << i << "] = " << output_data[i]
                  << ", expected = " << expected << std::endl;
        EXPECT_NEAR(output_data[i], expected, 0.001f);
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
