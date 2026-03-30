/**
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
=======
>>>>>>> 3f685f5cb ([chg][normal]1.更新copyright；2.解决codecheck问题)
=======
>>>>>>> 71088cac892cc2cfaf303e12cdbd59a3c7047cfa
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
<<<<<<< HEAD
<<<<<<< HEAD
=======
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
>>>>>>> b06578234 ([add][normal]1.提交Ascend C实现的Fill算子)
=======
>>>>>>> 3f685f5cb ([chg][normal]1.更新copyright；2.解决codecheck问题)
=======
>>>>>>> 71088cac892cc2cfaf303e12cdbd59a3c7047cfa

/*!
 * \file fill_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
<<<<<<< HEAD
<<<<<<< HEAD
#include "../op_kernel/fill_tiling_data.h"
#include "../op_kernel/fill_tiling_key.h"
=======
#include "fill/op_kernel/fill_tiling_data.h"
#include "fill/op_kernel/fill_tiling_key.h"
>>>>>>> b06578234 ([add][normal]1.提交Ascend C实现的Fill算子)
=======
#include "../op_kernel/fill_tiling_data.h"
#include "../op_kernel/fill_tiling_key.h"
>>>>>>> 71088cac892cc2cfaf303e12cdbd59a3c7047cfa

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 1;

// tiling 分发入口
static ge::graphStatus FillTilingFunc(gert::TilingContext* context)
{
    FillTilingData* tiling = context->GetTilingData<FillTilingData>();
    uint64_t ubLength = 0;
    uint32_t bigCoreDataNum = 0;
    uint32_t bigCoreLoopNum = 0;
    uint32_t bigCoreTailDataNum = 0;

    // uint32_t sizeofdatatype;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNum();  // 40
    if (coreNum == 0) {
        throw std::runtime_error("coreNum must not be 0");
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubLength);

    // Based on the input length and the number of inputs, the number of bytes of
    // the input data type is obtained
    uint32_t inputDataNum = 1;
    const gert::StorageShape *x1_shape = context->GetInputShape(0);
    const gert::Tensor *dimsTensor = context->GetInputTensor(0);
    const int64_t *dimsData = dimsTensor->GetData<int64_t>();
    auto x1_dim = x1_shape->GetStorageShape().GetDim(0);
    for (int i = 0; i < x1_dim; i++) {
        inputDataNum *= dimsData[i];
    }

    uint32_t dataTypeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(1)->GetDataType(), dataTypeLength);
    uint32_t inputLength = static_cast<uint32_t>(inputDataNum * dataTypeLength);

    // If it's int8, there are 1 more half TBUFs
    uint32_t ubPartNum = (dataTypeLength == 1) ? 3 : 1;
    uint32_t ubPartLength =
        static_cast<uint32_t>(ubLength) / static_cast<uint32_t>(ubPartNum) / static_cast<uint32_t>(BUFFER_NUM);

    auto dt = context->GetInputDesc(1)->GetDataType();
    if (dt == ge::DT_INT64) {
        dataTypeLength = 4;
        ubPartLength = static_cast<uint32_t>(256U * 64U);
    }

    // The number of 32B data blocks that can be used for each data. DOUBLE BUFFER
    // is already counted here
    uint32_t ubPartBlockNum = ubPartLength / BLOCK_SIZE;
    uint32_t ubPartDataNum = (ubPartBlockNum * BLOCK_SIZE) / dataTypeLength;

    // Input data for 32B alignment
    uint32_t inputLengthAlign32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);

    if (ubPartDataNum >= inputDataNum) {
        coreNum = 1;
    } else {
        // There is at least 32B of data on each core, satisfying several settings
        // for several cores. The maximum number of audits is the actual number of
        // audits
        coreNum = (coreNum < inputLengthAlign32 / BLOCK_SIZE) ? coreNum : inputLengthAlign32 / BLOCK_SIZE;
    }

    uint32_t everyCoreInputBlockNum = inputLengthAlign32 / BLOCK_SIZE / coreNum;
    uint32_t tailBlockNum = (inputLengthAlign32 / BLOCK_SIZE) % coreNum;

    // Small chunks are calculated and sliced several times using the number of
    // data on each core
    uint32_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / dataTypeLength;
    uint32_t smallCoreLoopNum = smallCoreDataNum / ubPartDataNum;
    smallCoreLoopNum = (everyCoreInputBlockNum % ubPartDataNum) == 0 ? smallCoreLoopNum : smallCoreLoopNum + 1;
    // Tail block calculation for small chunks of data
    uint32_t smallCoreTailDataNum = smallCoreDataNum - ubPartDataNum * (smallCoreLoopNum - 1);
    smallCoreTailDataNum = smallCoreTailDataNum == 0 ? ubPartDataNum : smallCoreTailDataNum;

    if (0 != tailBlockNum) {
        everyCoreInputBlockNum += 1;
        bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / dataTypeLength;
        bigCoreLoopNum = bigCoreDataNum / ubPartDataNum;
        bigCoreLoopNum = (everyCoreInputBlockNum % ubPartDataNum) == 0 ? bigCoreLoopNum : bigCoreLoopNum + 1;
        bigCoreTailDataNum = bigCoreDataNum - ubPartDataNum * (bigCoreLoopNum - 1);
        bigCoreTailDataNum = bigCoreTailDataNum == 0 ? ubPartDataNum : bigCoreTailDataNum;
        context->SetTilingKey(1);
    } else {
        context->SetTilingKey(0);
    }

    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->ubPartDataNum = ubPartDataNum;
    tiling->smallCoreTailDataNum = smallCoreTailDataNum;
    tiling->bigCoreTailDataNum = bigCoreTailDataNum;
    tiling->smallCoreLoopNum = smallCoreLoopNum;
    tiling->bigCoreLoopNum = bigCoreLoopNum;
    tiling->tailBlockNum = tailBlockNum;

    context->SetBlockDim(coreNum);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Fill).Tiling(FillTilingFunc);
} // namespace optiling
