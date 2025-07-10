/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file test_is_finite.cpp
 * \brief
 */

#include <array>
#include <vector>
#include <iostream>
#include <string>
#include <cstdint>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "is_finite_tiling.h"
#include "../data_utils.h"

extern "C" __global__ __aicore__ void is_finite(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, 
    GM_ADDR tiling);

class is_finite_test : public testing::Test {
protected:
    static void SetUpTestCase() {
        std::cout << "is_finite_test SetUp\n" << std::endl;
    }
    static void TearDownTestCase() {
        std::cout << "is_finite_test TearDown\n" << std::endl;
    }
};

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b) {
    return (a + b - 1) / b * b;
}



TEST_F(is_finite_test, test_case_float16_1) {
    system(
        "cp -rf "
        "../../../../../../../ops/built-in/tests/ut/fast_op_test/is_finite/isfinite_data ./");
    system("chmod -R 755 ./is_finite_data/");
    system("cd ./is_finite_data/ && python3 gen_data.py '(128, 64)' 'float16'");
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(half);
    size_t outputByteSize = dataCount * sizeof(bool);
    size_t tiling_data_size = sizeof(IsFiniteTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    std::string fileName = "./is_finite_data/float16_input_t_is_finite.bin";;
    ReadFile(fileName, inputByteSize, x, inputByteSize);
    IsFiniteTilingData* tilingDatafromBin = reinterpret_cast<IsFiniteTilingData*>(tiling);


    tilingDatafromBin->totalDataCount = dataCount;
    tilingDatafromBin->usableUbSize = 32 * 1024;
    tilingDatafromBin->needCoreNum = 1;
    tilingDatafromBin->perCoreDataCount = dataCount;
    tilingDatafromBin->tailDataCoreNum = 0;
    tilingDatafromBin->lastCoreDataCount = dataCount;

    ICPU_SET_TILING_KEY(1); // float16
    ICPU_RUN_KF(is_finite, blockDim, x, y, workspace, tiling);

    
    fileName = "./is_finite_data/float16_output_t_is_finite.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./is_finite_data/ && python3 compare_data.py 'float16'");
}

TEST_F(is_finite_test, test_case_float_2) {
    system(
        "cp -rf "
        "../../../../../../../ops/built-in/tests/ut/fast_op_test/is_finite/is_finite_data ./");
    system("chmod -R 755 ./is_finite_data/");
    system("cd ./is_finite_data/ && python3 gen_data.py '(256, 33)' 'float32'");
    uint32_t dataCount = 256 * 33;
    size_t inputByteSize = dataCount * sizeof(float);
    size_t outputByteSize = dataCount * sizeof(bool);
    size_t tiling_data_size = sizeof(IsFiniteTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    std::string fileName = "./is_finite_data/float32_input_t_is_finite.bin";
    ReadFile(fileName, inputByteSize, x, inputByteSize);
    IsFiniteTilingData* tilingDatafromBin = reinterpret_cast<IsFiniteTilingData*>(tiling);


    tilingDatafromBin->totalDataCount = dataCount;
    tilingDatafromBin->usableUbSize = 32 * 1024;
    tilingDatafromBin->needCoreNum = 1;
    tilingDatafromBin->perCoreDataCount = dataCount;
    tilingDatafromBin->tailDataCoreNum = 0;
    tilingDatafromBin->lastCoreDataCount = dataCount;

    ICPU_SET_TILING_KEY(2); // float
    ICPU_RUN_KF(is_finite, blockDim, x, y, workspace, tiling);

    
    fileName = "./is_finite_data/float32_output_t_is_finite.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./is_finite_data/ && python3 compare_data.py 'float32'");
}

TEST_F(is_finite_test, test_case_bfloat16_3) {
    system(
        "cp -rf "
        "../../../../../../../ops/built-in/tests/ut/fast_op_test/is_finite/is_finite_data ./");
    system("chmod -R 755 ./is_finite_data/");
    system("cd ./is_finite_data/ && python3 gen_data.py '(128, 64)' 'bfloat16'");
    uint32_t dataCount = 128 * 64;
    size_t inputByteSize = dataCount * sizeof(half);
    size_t outputByteSize = dataCount * sizeof(bool);
    size_t tiling_data_size = sizeof(IsFiniteTilingData);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);
    uint32_t blockDim = 1;

    std::string fileName = "./is_finite_data/bfloat16_input_t_is_finite.bin";
    ReadFile(fileName, inputByteSize, x, inputByteSize);
    IsFiniteTilingData* tilingDatafromBin = reinterpret_cast<IsFiniteTilingData*>(tiling);


    tilingDatafromBin->totalDataCount = dataCount;
    tilingDatafromBin->usableUbSize = 32 * 1024;
    tilingDatafromBin->needCoreNum = 1;
    tilingDatafromBin->perCoreDataCount = dataCount;
    tilingDatafromBin->tailDataCoreNum = 0;
    tilingDatafromBin->lastCoreDataCount = dataCount;

    ICPU_SET_TILING_KEY(3); // bfloat16
    ICPU_RUN_KF(is_finite, blockDim, x, y, workspace, tiling);

    
    fileName = "./is_finite_data/bfloat16_output_t_is_finite.bin";
    WriteFile(fileName, y, outputByteSize);

    AscendC::GmFree((void*)(x));
    AscendC::GmFree((void*)(y));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./is_finite_data/ && python3 compare_data.py 'bfloat16'");
}

