/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_reduce_nansum.cpp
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

#include "../../../op_kernel/reduce_nansum.cpp"

using namespace std;

constexpr uint32_t INPUT_ROWS = 2;
constexpr uint32_t INPUT_COLS = 3;
constexpr uint32_t INPUT_DATA_NUM = INPUT_ROWS * INPUT_COLS;

class ReduceNansumTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "reduce_nansum_test SetUp" << std::endl;
        const string cmd = "cp -rf " + dataPath + " ./";
        system(cmd.c_str());
        system("chmod -R 755 ./reduce_nansum_data/");
    }
    static void TearDownTestCase()
    {
        std::cout << "reduce_nansum_test TearDown" << std::endl;
    }
private:
    const static std::string rootPath;
    const static std::string dataPath;
};

const std::string ReduceNansumTest::rootPath = "../../../../";
const std::string ReduceNansumTest::dataPath = rootPath + "experimental/math/reduce_nansum/tests/ut/op_kernel/reduce_nansum_data";

template <typename T1, typename T2>
inline T1 CeilAlign(T1 a, T2 b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b * b;
}

TEST_F(ReduceNansumTest, test_case_float32_axes0_keepdim_true)
{
    uint32_t blockDim = 1;
    system("cd ./reduce_nansum_data/ && python3 gen_data.py '(2, 3)' 'float32' 0 'True'");

    uint32_t dataCount = INPUT_DATA_NUM;
    size_t inputByteSize = dataCount * sizeof(float);

    std::string self_fileName = "./reduce_nansum_data/float32_input_self_reduce_nansum.bin";

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(self_fileName, inputByteSize, self, inputByteSize);

    size_t outputByteSize = INPUT_COLS * sizeof(float);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ReduceNansumTilingData));

    ReduceNansumTilingData* tilingData = reinterpret_cast<ReduceNansumTilingData*>(tiling);

    tilingData->smallCoreDataNum = 0;
    tilingData->bigCoreDataNum = INPUT_DATA_NUM;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 0;
    tilingData->tileDataNum = INPUT_DATA_NUM;
    tilingData->smallTailDataNum = 0;
    tilingData->bigTailDataNum = INPUT_DATA_NUM;
    tilingData->tailBlockNum = 1;
    tilingData->dataTypeId = 0; // float
    tilingData->rows = INPUT_ROWS;
    tilingData->cols = INPUT_COLS;
    tilingData->axes = 0;
    tilingData->keepdims = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = reduce_nansum<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, self, out, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./reduce_nansum_data/float32_output_out_reduce_nansum.bin";
    WriteFile(fileName, out, outputByteSize);

    AscendC::GmFree((void*)(self));
    AscendC::GmFree((void*)(out));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./reduce_nansum_data/ && python3 compare_data.py 'float32'");
}

TEST_F(ReduceNansumTest, test_case_float32_axes1_keepdim_true)
{
    uint32_t blockDim = 1;
    system("cd ./reduce_nansum_data/ && python3 gen_data.py '(2, 3)' 'float32' 1 'True'");

    uint32_t dataCount = INPUT_DATA_NUM;
    size_t inputByteSize = dataCount * sizeof(float);

    std::string self_fileName = "./reduce_nansum_data/float32_input_self_reduce_nansum.bin";

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(self_fileName, inputByteSize, self, inputByteSize);

    size_t outputByteSize = INPUT_ROWS * sizeof(float);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ReduceNansumTilingData));

    ReduceNansumTilingData* tilingData = reinterpret_cast<ReduceNansumTilingData*>(tiling);

    tilingData->smallCoreDataNum = 0;
    tilingData->bigCoreDataNum = INPUT_DATA_NUM;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 0;
    tilingData->tileDataNum = INPUT_DATA_NUM;
    tilingData->smallTailDataNum = 0;
    tilingData->bigTailDataNum = INPUT_DATA_NUM;
    tilingData->tailBlockNum = 1;
    tilingData->dataTypeId = 0; // float
    tilingData->rows = INPUT_ROWS;
    tilingData->cols = INPUT_COLS;
    tilingData->axes = 1;
    tilingData->keepdims = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = reduce_nansum<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, self, out, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./reduce_nansum_data/float32_output_out_reduce_nansum.bin";
    WriteFile(fileName, out, outputByteSize);

    AscendC::GmFree((void*)(self));
    AscendC::GmFree((void*)(out));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./reduce_nansum_data/ && python3 compare_data.py 'float32'");
}

TEST_F(ReduceNansumTest, test_case_float32_axes_all_keepdim_true)
{
    uint32_t blockDim = 1;
    system("cd ./reduce_nansum_data/ && python3 gen_data.py '(2, 3)' 'float32' -1 'True'");

    uint32_t dataCount = INPUT_DATA_NUM;
    size_t inputByteSize = dataCount * sizeof(float);

    std::string self_fileName = "./reduce_nansum_data/float32_input_self_reduce_nansum.bin";

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(self_fileName, inputByteSize, self, inputByteSize);

    size_t outputByteSize = 1 * sizeof(float);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ReduceNansumTilingData));

    ReduceNansumTilingData* tilingData = reinterpret_cast<ReduceNansumTilingData*>(tiling);

    tilingData->smallCoreDataNum = 0;
    tilingData->bigCoreDataNum = INPUT_DATA_NUM;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 0;
    tilingData->tileDataNum = INPUT_DATA_NUM;
    tilingData->smallTailDataNum = 0;
    tilingData->bigTailDataNum = INPUT_DATA_NUM;
    tilingData->tailBlockNum = 1;
    tilingData->dataTypeId = 0; // float
    tilingData->rows = INPUT_ROWS;
    tilingData->cols = INPUT_COLS;
    tilingData->axes = 2; // -1 maps to 2 for all axes
    tilingData->keepdims = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = reduce_nansum<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, self, out, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./reduce_nansum_data/float32_output_out_reduce_nansum.bin";
    WriteFile(fileName, out, outputByteSize);

    AscendC::GmFree((void*)(self));
    AscendC::GmFree((void*)(out));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./reduce_nansum_data/ && python3 compare_data.py 'float32'");
}

TEST_F(ReduceNansumTest, test_case_float16_axes0_keepdim_true)
{
    uint32_t blockDim = 1;
    system("cd ./reduce_nansum_data/ && python3 gen_data.py '(2, 3)' 'float16' 0 'True'");

    uint32_t dataCount = INPUT_DATA_NUM;
    size_t inputByteSize = dataCount * sizeof(float16_t);

    std::string self_fileName = "./reduce_nansum_data/float16_input_self_reduce_nansum.bin";

    uint8_t* self = (uint8_t*)AscendC::GmAlloc(CeilAlign(inputByteSize, 32));

    ReadFile(self_fileName, inputByteSize, self, inputByteSize);

    size_t outputByteSize = INPUT_COLS * sizeof(float16_t);
    uint8_t* out = (uint8_t*)AscendC::GmAlloc(CeilAlign(outputByteSize, 32));

    size_t workspaceSize = 32 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(ReduceNansumTilingData));

    ReduceNansumTilingData* tilingData = reinterpret_cast<ReduceNansumTilingData*>(tiling);

    tilingData->smallCoreDataNum = 0;
    tilingData->bigCoreDataNum = INPUT_DATA_NUM;
    tilingData->finalBigTileNum = 1;
    tilingData->finalSmallTileNum = 0;
    tilingData->tileDataNum = INPUT_DATA_NUM;
    tilingData->smallTailDataNum = 0;
    tilingData->bigTailDataNum = INPUT_DATA_NUM;
    tilingData->tailBlockNum = 1;
    tilingData->dataTypeId = 1; // float16
    tilingData->rows = INPUT_ROWS;
    tilingData->cols = INPUT_COLS;
    tilingData->axes = 0;
    tilingData->keepdims = 1;

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto func = reduce_nansum<ELEMENTWISE_TPL_SCH_MODE_0>;
    ICPU_RUN_KF(func, blockDim, self, out, workspace, (uint8_t*)(tilingData));

    std::string fileName = "./reduce_nansum_data/float16_output_out_reduce_nansum.bin";
    WriteFile(fileName, out, outputByteSize);

    AscendC::GmFree((void*)(self));
    AscendC::GmFree((void*)(out));
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    system("cd ./reduce_nansum_data/ && python3 compare_data.py 'float16'");
}
