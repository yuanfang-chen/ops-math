/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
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
#include <type_traits>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "reduce_nansum_tiling_def.h"
#include "data_utils.h"

using namespace std;

#ifndef DTYPE_X
#define DTYPE_X float
#endif

extern "C" __global__ __aicore__ void reduce_nansum(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

class reduce_nansum_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "reduce_nansum SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "reduce_nansum TearDown\n" << endl;
    }
};

template <typename T>
struct DataTypeName {
    static constexpr const char* val = "unknown";
};
template <>
struct DataTypeName<float> {
    static constexpr const char* val = "float32";
};
template <>
struct DataTypeName<half> {
    static constexpr const char* val = "float16";
};
#if !(defined(__NPU_ARCH__) && __NPU_ARCH__ == 3003)
template <>
struct DataTypeName<bfloat16_t> {
    static constexpr const char* val = "bfloat16_t";
};
#endif

TEST_F(reduce_nansum_test, test_reduce_nansum_kernel_basic)
{
    const char* dtypeStr = DataTypeName<DTYPE_X>::val;
    std::cout << ">>> Current Test Type: " << dtypeStr << std::endl;

    system(
        "cp -rf "
        "../../../../math/reduce_nansum/tests/ut/op_kernel/reduce_nansum_data ./");
    system("chmod -R 755 ./reduce_nansum_data/");

    std::string genCmd = std::string("cd ./reduce_nansum_data/ && python3 gen_data.py '(4, 128)' '0' '1' '") + dtypeStr + "'";
    system(genCmd.c_str());

    size_t M = 4;
    size_t N = 128;

    size_t xFileSize = M * N * sizeof(DTYPE_X);
    size_t yFileSize = N * sizeof(DTYPE_X);  // axes=0, keepdims=1

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(xFileSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yFileSize);

    uint64_t tilingKey = 0;
    uint32_t blockDim = 1;
    size_t workspaceFileSize = 16781184;
    size_t tilingDataSize = sizeof(ReduceNansumTilingData);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceFileSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tilingDataSize);

    std::string xFileName = std::string("./reduce_nansum_data/") + dtypeStr + "_input_x.bin";

    ReadFile(xFileName, xFileSize, x, xFileSize);

    ReduceNansumTilingData* tilingDatafromBin = reinterpret_cast<ReduceNansumTilingData*>(tiling);
    tilingDatafromBin->smallCoreDataNum = 512;
    tilingDatafromBin->bigCoreDataNum = 512;
    tilingDatafromBin->tileDataNum = 512;
    tilingDatafromBin->smallTailDataNum = 512;
    tilingDatafromBin->bigTailDataNum = 512;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->dataTypeId = 0;
    tilingDatafromBin->rows = 4;
    tilingDatafromBin->cols = 128;
    tilingDatafromBin->axes = 0;
    tilingDatafromBin->keepdims = 1;

    ICPU_SET_TILING_KEY(tilingKey);
    ICPU_RUN_KF(reduce_nansum, blockDim, x, y, workspace, (uint8_t*)tilingDatafromBin);

    std::string yFileName = std::string("./reduce_nansum_data/") + dtypeStr + "_output_reduce_nansum.bin";
    WriteFile(yFileName, y, yFileSize);

    AscendC::GmFree((void*)x);
    AscendC::GmFree((void*)y);
    AscendC::GmFree((void*)workspace);
    AscendC::GmFree((void*)tiling);

    std::string compareCmd = std::string("cd ./reduce_nansum_data/ && python3 compare_data.py '") + dtypeStr + "'";
    system(compareCmd.c_str());
}
