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

#include <cstdint>

using namespace std;

extern "C" __global__ __aicore__ void signbit(GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling);
class signbit_test : public testing::Test {
    protected:
    static void SetUpTestCase() {
        cout << "signbit_test SetUp\n" << endl;
    }
    static void TearDownTestCase() {
        cout << "signbite_test TearDown\n" << endl;
    }
};

// TEST_F(signbit_test, test_case_fp32) {
//     uint32_t totalLength = 8;

//     // inputs
//     size_t x_size = totalLength * sizeof(float);
//     size_t y_size = totalLength * sizeof(float);
//     size_t tiling_data_size = sizeof(SignbitTilingData);

//     uint8_t *x = (uint8_t*)AscendC::GmAlloc(x_size);
//     uint8_t *workspace = (uint8_t *)AscendC::GmAlloc(1024 * 16 * 1024);
//     uint8_t *tiling = (uint8_t *)AscendC::GmAlloc(tiling_data_size);
//     uint32_t numBlocks = 1;
//     system("cp -r ../../../../math/signbit/tests/ut/op_kernel/signbit_data ./");
//     system("chmod -R 755 ./signbit_data/");
//     system("cd ./signbit_data/ && rm -rf ./*bin");
//     system("cd ./signbit_data/ && python3 gen_data.py 8 float32");
//     system("cd ./signbit_data/ && python3 gen_tiling.py 8 float32");

//     char * path_ = get_current_dir_name();
//     string path(path_);
//     ReadFile(path + "/signbit_data/input_x.bin", x_size, x, x_size);
//     ReadFile(path + "/signbit_data/tiling.bin", tiling_data_size, tiling, tiling_data_size);

//     SignbitTilingData* tilingDatafromBin = reinterpret_cast<SignbitTilingData*>(tiling);
//     tilingDatafromBin->totalLength = 8;
//     tilingDatafromBin->formerNum = 0;
//     tilingDatafromBin->tailNum = 1;
//     tilingDatafromBin->formerLength = 8;
//     tilingDatafromBin->tailLength = 8;
//     tilingDatafromBin->alignNum = 8;
//     tilingDatafromBin->totalLengthAligned = 8;
//     tilingDatafromBin->tileLength = 6464;
//     tilingDatafromBin->dataPerRepeat = 64;

//     tilingDataPointer->dim0=1;
//     tilingDataPointer->coreNum=56;  
//     tilingDataPointer->ubFormer=26
//     tilingDataPointer->blockFormer=1;
//     tilingDataPointer->blockNum=1;                   
//     tilingDataPointer->ubLoopOfFormerBlock=1;      
//     tilingDataPointer->ubLoopOfTailBlock=1;      
//     tilingDataPointer->ubTailOfFormerBlock=1;                            
//     tilingDataPointer->ubTailOfTailBlock=1;                           
//     tilingDataPointer->elemNum=1;                            
//     tilingDataPointer->scheMode=1;

//     auto signbit_kernel = [](GM_ADDR x, GM_ADDR workspace, GM_ADDR tiling) {
//             ::signbit(x, y, workspace, tiling);
//         };

//     ICPU_SET_TILING_KEY(2);
//     AscendC::SetKernelMode(KernelMode::AIV_MODE);
//     ICPU_RUN_KF(signbit_kernel, numBlocks, x, y, workspace, tiling);

//     AscendC::GmFree(x);
//     AscendC::GmFree(y);
//     AscendC::GmFree(workspace);
//     AscendC::GmFree(tiling);
//     free(path_);
// }
