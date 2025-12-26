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
#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include "tikicpulib.h"
#include "data_utils.h"
#include "string.h"
#include <iostream>
#include <string>
#endif
#include "../../../op_kernel/bitwise_and.cpp"
#include "../../../op_kernel/bitwise_and_tiling_data.h"
#include <cstdint>

using namespace std;

constexpr uint32_t smallCoreDataNum = 2048;
constexpr uint32_t bigCoreDataNum = 2112;
constexpr uint32_t tileDataNum = 4032;
constexpr uint32_t smallTailDataNum = 2048;
constexpr uint32_t bigTailDataNum = 2112;
constexpr uint32_t tmpTileDataNum = 8064;
constexpr uint32_t tmpSmallTailDataNum = 4096;
constexpr uint32_t tmpBigTailDataNum = 4224;

class bitwise_and_test : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        cout << "bitwise_and_test SetUp\n" << endl;
    }
    static void TearDownTestCase()
    {
        cout << "bitwise_and_test TearDown\n" << endl;
    }
};

TEST_F(bitwise_and_test, test_case_0)
{
    size_t x1ByteSize = 32 * 4 * 4 * 4 * sizeof(int32_t);
    size_t x2ByteSize = 32 * 4 * 4 * 4 * sizeof(int32_t);
    size_t yByteSize = 32 * 4 * 4 * 4 * sizeof(int32_t);
    size_t tiling_data_size = sizeof(BitwiseAndTilingData);
    uint32_t blockDim = 1;

    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(x1ByteSize);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(x2ByteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(yByteSize);

    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(1024 * 1024 * 16);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(tiling_data_size);

    char* path_ = get_current_dir_name();
    string path(path_);

    BitwiseAndTilingData* tilingDatafromBin = reinterpret_cast<BitwiseAndTilingData*>(tiling);

    tilingDatafromBin->smallCoreDataNum = smallCoreDataNum;
    tilingDatafromBin->bigCoreDataNum = bigCoreDataNum;
    tilingDatafromBin->tileDataNum = tileDataNum;
    tilingDatafromBin->smallTailDataNum = smallTailDataNum;
    tilingDatafromBin->bigTailDataNum = bigTailDataNum;
    tilingDatafromBin->finalSmallTileNum = 1;
    tilingDatafromBin->finalBigTileNum = 1;
    tilingDatafromBin->tailBlockNum = 0;
    tilingDatafromBin->tmpTileDataNum = tmpTileDataNum;
    tilingDatafromBin->tmpSmallTailDataNum = tmpSmallTailDataNum;
    tilingDatafromBin->tmpBigTailDataNum = tmpBigTailDataNum;

    auto KernelBitwiseAnd = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
        ::bitwise_and<0>(x1, x2, y, workspace, tiling);
    };

    ICPU_SET_TILING_KEY(0);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(KernelBitwiseAnd, blockDim, x1, x2, y, workspace, (uint8_t *)(tilingDatafromBin));

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
    free(path_);
}