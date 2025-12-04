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
 * \file log_softmax_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/log_softmax_grad_tiling_data.h"
#include "../op_kernel/log_softmax_grad_tiling_key.h"

namespace optiling {

using namespace ge;

struct LogSoftmaxGradCompileInfo {};

static ge::graphStatus TilingParseForLogSoftmaxGrad([[maybe_unused]] gert::TilingParseContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, uint64_t& coreNum) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    // 获取ubsize coreNum
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "Invalid coreNum, must > 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "Invalid ubSize, must > 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// static ge::graphStatus SetWorkspaceSize(gert::TilingContext* context, const size_t usrSize = 0) {
//     OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
//     auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
//     uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
//     // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
//     size_t* currentWorkspace = context->GetWorkspaceSizes(1);
//     currentWorkspace[0] = usrSize + sysWorkspaceSize;
//     return ge::GRAPH_SUCCESS;
// }

// static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, uint64_t ubSize, uint64_t& inputNum,
//                                          uint64_t& inputBytes, uint64_t& tileBlockNum, uint64_t& tileDataNum,
//                                          uint64_t& inputLengthAlgin32) {
//     OP_CHECK_IF(context == nullptr || context->GetInputShape(0) == nullptr, OP_LOGE(context, "context is nullptr"),
//                 return ge::GRAPH_FAILED);
//     inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
//     uint32_t typeLength = 0;
//     ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
//     uint64_t inputLength = inputNum * typeLength;
//     if (inputNum == 0) {
//         return ge::GRAPH_FAILED;
//     }
//     inputBytes = inputLength / inputNum;
//     uint64_t ubDataNumber =
//         (context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT) ? UB_DATA_NUM_FLOAT : UB_DATA_NUM_OTHER;
//     tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
//     if (inputBytes == 0) {
//         return ge::GRAPH_FAILED;
//     }
//     tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
//     inputLengthAlgin32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
//     return ge::GRAPH_SUCCESS;
// }

static ge::graphStatus LogSoftmaxGradTilingFunc(gert::TilingContext* context) {
    LogSoftmaxGradTilingData* tilingData = context->GetTilingData<LogSoftmaxGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);

    // 获取平台运行信息
    uint64_t ubSize, coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    // 获取输入数据信息
    // const gert::RuntimeAttrs* attrs = context->GetAttrs();

    // uint64_t inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin32;
    // ret = GetShapeAttrsInfo(context, ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin32);
    // OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // // 计算coreNum
    // if (tileDataNum >= inputNum) {
    //     coreNum = 1;
    // } else {
    //     // There is at least 32B of data on each core, satisfying several settings for several cores. The maximum number
    //     // of audits is the actual number of audits
    //     coreNum = (static_cast<uint64_t>(coreNum) < inputLengthAlgin32 / BLOCK_SIZE) ? coreNum
    //                                                                                  : inputLengthAlgin32 / BLOCK_SIZE;
    // }
    // // 计算每个core处理的数据块数
    // uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum;
    // uint64_t finalSmallTileNum, finalBigTileNum, tailBlockNum;
    // ret = CalculateCoreBlockNums(inputLengthAlgin32, coreNum, tileBlockNum, inputBytes, tileDataNum, smallCoreDataNum,
    //                              bigCoreDataNum, smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum,
    //                              tailBlockNum);
    // OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "CalculateCoreBlockNums error"), return ge::GRAPH_FAILED);
    // // 设置tiling数据
    // tilingData->smallCoreDataNum = static_cast<uint64_t>(smallCoreDataNum);
    // tilingData->bigCoreDataNum = static_cast<uint64_t>(bigCoreDataNum);
    // tilingData->tileDataNum = static_cast<uint64_t>(tileDataNum);
    // tilingData->smallTailDataNum = static_cast<uint64_t>(smallTailDataNum);
    // tilingData->bigTailDataNum = static_cast<uint64_t>(bigTailDataNum);
    // tilingData->finalSmallTileNum = static_cast<uint64_t>(finalSmallTileNum);
    // tilingData->finalBigTileNum = static_cast<uint64_t>(finalBigTileNum);
    // tilingData->tailBlockNum = static_cast<uint64_t>(tailBlockNum);
    // // 计算workspace大小
    // OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
    //             return ge::GRAPH_FAILED);
    // uint64_t tilingKey = 0;
    // tilingKey = GET_TPL_TILING_KEY(0);
    // context->SetTilingKey(tilingKey);
    // context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxGrad)
    .Tiling(LogSoftmaxGradTilingFunc)
    .TilingParse<LogSoftmaxGradCompileInfo>(TilingParseForLogSoftmaxGrad);
}  // namespace optiling
