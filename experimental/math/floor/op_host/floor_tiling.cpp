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
 * \file floor_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/floor_tiling_data.h"
#include "../op_kernel/floor_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t BLOCK_SIZE = 512U;            // 操作地址512B对齐
constexpr uint32_t UB_DATA_NUM_FLOAT = 4U;      // 对应DT_FLOAT类型的ub分块数量
constexpr uint32_t UB_DATA_NUM_OTHER = 6U;      // 对应其他数据类型的ub分块数量
constexpr uint32_t MIN_ELEM_PER_CORE = 512U;    // 每个核最少处理的数据量
constexpr uint32_t DATA_COPY_ALIGN_BYTES = 32U; // DataCopy需要32字节对齐

struct FloorCompileInfo {};

static ge::graphStatus TilingParseForFloor([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context, uint64_t ubSize, uint64_t& inputNum, uint64_t& inputBytes, uint64_t& tileBlockNum,
    uint64_t& tileDataNum, uint64_t& inputLengthAlgin)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    inputNum = inputShape->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    uint64_t inputLength = inputNum * typeLength;
    if (inputNum == 0) {
        return ge::GRAPH_FAILED;
    }
    inputBytes = inputLength / inputNum;
    uint64_t ubDataNumber =
        (context->GetInputDesc(0)->GetDataType() == ge::DT_FLOAT) ? UB_DATA_NUM_FLOAT : UB_DATA_NUM_OTHER;
    tileBlockNum = (ubSize / BLOCK_SIZE) / ubDataNumber;
    if (inputBytes == 0) {
        return ge::GRAPH_FAILED;
    }
    tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
    inputLengthAlgin = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CalculateCoreBlockNums(
    gert::TilingContext* context, uint64_t inputLengthAlgin, int64_t coreNum, uint64_t tileBlockNum,
    uint64_t inputBytes, uint64_t tileDataNum, uint32_t typeLength, FloorTilingData* tiling)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (0 == BLOCK_SIZE || 0 == coreNum || 0 == tileBlockNum || 0 == inputBytes) {
        return ge::GRAPH_FAILED;
    }
    uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE / coreNum;
    tiling->tailBlockNum = (inputLengthAlgin / BLOCK_SIZE) % coreNum;
    tiling->smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    tiling->finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    tiling->smallTailDataNum = tiling->smallCoreDataNum - (tileDataNum * smallTileNum);
    tiling->smallTailDataNum = tiling->smallTailDataNum == 0 ? tileDataNum : tiling->smallTailDataNum;

    everyCoreInputBlockNum += 1;
    tiling->bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    tiling->finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    tiling->bigTailDataNum = tiling->bigCoreDataNum - tileDataNum * bigTileNum;
    tiling->bigTailDataNum = tiling->bigTailDataNum == 0 ? tileDataNum : tiling->bigTailDataNum;

    // 计算对齐后的tail数据量
    uint64_t smallTailBytes = tiling->smallTailDataNum * typeLength;
    uint64_t smallAlignBytes = (smallTailBytes + DATA_COPY_ALIGN_BYTES - 1) / DATA_COPY_ALIGN_BYTES * DATA_COPY_ALIGN_BYTES;
    uint64_t smallMaxAvailableBytes = (tiling->smallCoreDataNum - (tiling->finalSmallTileNum - 1) * tileDataNum) * typeLength;
    uint64_t smallCopyBytes = (smallAlignBytes < smallMaxAvailableBytes) ? smallAlignBytes : smallMaxAvailableBytes;
    tiling->smallTailDataNumAligned = smallCopyBytes / typeLength;

    uint64_t bigTailBytes = tiling->bigTailDataNum * typeLength;
    uint64_t bigAlignBytes = (bigTailBytes + DATA_COPY_ALIGN_BYTES - 1) / DATA_COPY_ALIGN_BYTES * DATA_COPY_ALIGN_BYTES;
    uint64_t bigMaxAvailableBytes = (tiling->bigCoreDataNum - (tiling->finalBigTileNum - 1) * tileDataNum) * typeLength;
    uint64_t bigCopyBytes = (bigAlignBytes < bigMaxAvailableBytes) ? bigAlignBytes : bigMaxAvailableBytes;
    tiling->bigTailDataNumAligned = bigCopyBytes / typeLength;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FloorTilingFunc(gert::TilingContext* context)
{
    FloorTilingData* tiling = context->GetTilingData<FloorTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FloorTilingData), 0, sizeof(FloorTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    
    // 1. 获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    
    // 2. 获取输入数据信息
    uint64_t inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin;
    ret = GetShapeAttrsInfo(context, ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);

    const uint64_t minElemPerCore = MIN_ELEM_PER_CORE;

    // 3. 计算需要的core数量
    if (inputNum <= minElemPerCore) {
        coreNum = 1;
    } else {
        uint64_t maxAllowedCores = inputNum / minElemPerCore;        //每个核处理的数据不能少于 minElemPerCore 个
        if (static_cast<uint64_t>(coreNum) > maxAllowedCores) {   
            coreNum = static_cast<int64_t>(maxAllowedCores);
        }

        uint64_t maxBlockCores = inputLengthAlgin / BLOCK_SIZE;    // 每个核心处理的数据也不能少于 512B
        if (static_cast<uint64_t>(coreNum) > maxBlockCores) {
            coreNum = static_cast<int64_t>(maxBlockCores);
        }
    }

    // 4. 计算每个core处理的数据块数
    ret = CalculateCoreBlockNums(context, inputLengthAlgin, coreNum, tileBlockNum, inputBytes, tileDataNum, typeLength, tiling);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "CalculateCoreBlockNums error"), return ge::GRAPH_FAILED);
    
    // 5. 设置tiling数据（tileDataNum需要单独设置）
    tiling->tileDataNum = static_cast<uint64_t>(tileDataNum);
    
    // 计算workspace大小
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
        
    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(0);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Floor).Tiling(FloorTilingFunc).TilingParse<FloorCompileInfo>(TilingParseForFloor);
} // namespace optiling