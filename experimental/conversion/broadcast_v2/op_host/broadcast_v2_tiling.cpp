/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua<@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file broadcast_v2_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/broadcast_v2_tiling_data.h"
#include "../op_kernel/broadcast_v2_tiling_key.h"

#include "tiling/tiling_api.h"
namespace optiling {

using namespace Ops::Math::OpTiling;
const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 2;

const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

struct BroadcastV2CompileInfo {};

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    totalIdx = inputX->GetStorageShape().GetShapeSize();
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus BroadcastV2TilingFunc(gert::TilingContext* context)
{
    // 1. platform
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. shapes & dtype
    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);

    // handle empty input
    if (totalIdx <= 0) {
        BroadcastV2TilingData* tiling = context->GetTilingData<BroadcastV2TilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        memset_s(tiling, sizeof(BroadcastV2TilingData), 0, sizeof(BroadcastV2TilingData));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }

    // 3. workspace
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    BroadcastV2TilingData* tiling = context->GetTilingData<BroadcastV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(BroadcastV2TilingData), 0, sizeof(BroadcastV2TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    if (typeLength == 0) {
        OP_LOGE(context, "typeLength is 0");
        return ge::GRAPH_FAILED;
    }
    uint64_t inputBytes = static_cast<uint64_t>(typeLength);
    uint64_t inputLengthBytes = static_cast<uint64_t>(totalIdx) * inputBytes;

    // 获取广播属性
    const gert::RuntimeAttrs *broadcastattrs = context->GetAttrs();
    const uint32_t bufferMode = *(broadcastattrs->GetAttrPointer<uint32_t>(0));
    const uint32_t dim = *(broadcastattrs->GetAttrPointer<uint32_t>(1));
    const uint32_t isReuseSource = *(broadcastattrs->GetAttrPointer<uint32_t>(2));
    const uint32_t axis = *(broadcastattrs->GetAttrPointer<uint32_t>(3));
    const uint32_t num = *(broadcastattrs->GetAttrPointer<uint32_t>(4));

    const gert::StorageShape *src_shape = context->GetInputShape(0);
    uint32_t bLength, sLength;
    ge::Shape inputShapeForTmp, outputShapeForTmp;
    if (dim == 1) {
        bLength = src_shape->GetStorageShape().GetDim(0);
        sLength = 1;
        inputShapeForTmp = ge::Shape({static_cast<int64_t>(bLength)});
        outputShapeForTmp = ge::Shape({static_cast<int64_t>(bLength * num)});
    } else {
        bLength = src_shape->GetStorageShape().GetDim(0);
        sLength = src_shape->GetStorageShape().GetDim(1);
        inputShapeForTmp = ge::Shape({static_cast<int64_t>(bLength), static_cast<int64_t>(sLength)});
        if (axis == 0) {
            outputShapeForTmp = ge::Shape({static_cast<int64_t>(bLength * num), static_cast<int64_t>(sLength)});
        } else {
            outputShapeForTmp = ge::Shape({static_cast<int64_t>(bLength), static_cast<int64_t>(sLength * num)});
        }
    }

    // 计算tmpSize
    uint32_t maxsize = 0, minsize = 0;
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    AscendC::GetBroadCastMaxMinTmpSize(ascendcPlatform, inputShapeForTmp, outputShapeForTmp, typeLength,
                                       isReuseSource == 1, maxsize, minsize);
    uint32_t tmpSize;
    if (bufferMode == 0) tmpSize = 0;
    else if (bufferMode == 1) tmpSize = minsize;
    else if (bufferMode == 2) tmpSize = maxsize;
    else tmpSize = (maxsize + minsize) / 2;

    // 计算核分裂
    uint64_t blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    if (coreNum64 > blocksTotal) coreNum64 = blocksTotal;
    if (coreNum64 == 0ULL) coreNum64 = 1ULL;
    uint32_t finalCoreNum = static_cast<uint32_t>(coreNum64);

    uint64_t everyCoreInputBlockNum = blocksTotal / coreNum64;
    uint32_t tailBlockNum = static_cast<uint32_t>(blocksTotal % coreNum64);

    uint32_t smallCoreDataNum = static_cast<uint32_t>(everyCoreInputBlockNum * BLOCK_SIZE / inputBytes);
    uint32_t bigCoreDataNum = static_cast<uint32_t>((everyCoreInputBlockNum + 1) * BLOCK_SIZE / inputBytes);

    // 计算 tileDataNum (使 UB 可同时容纳 2 份 input/output buffer + tmp)
    uint64_t availableUB = (ubSize > tmpSize) ? (ubSize - tmpSize) : 0;
    // UB 使用模型：BUFFER_NUM * (tileInBytes + tileOutBytes) + tmpSize
    // = BUFFER_NUM * (tileDataNum * typeLength * (1 + num)) + tmpSize <= ubSize
    uint64_t denom = BUFFER_NUM * typeLength * (1 + num);
    uint32_t tileDataNum = (denom > 0) ? static_cast<uint32_t>(availableUB / denom) : 0;
    if (tileDataNum == 0) {
        OP_LOGE(context, "UB not enough for even 1 element after tmpSize reservation");
        return ge::GRAPH_FAILED;
    }

    // 二维：保证按列对齐整行
    if (dim == 2 && sLength > 0) {
        tileDataNum = (tileDataNum / sLength) * sLength;
        if (tileDataNum == 0) tileDataNum = sLength;
    }

    // 字节 32B 对齐（可选，减小碎片；若对性能不敏感也可删除）
    uint64_t tileBytes = static_cast<uint64_t>(tileDataNum) * typeLength;
    tileBytes = (tileBytes / 32U) * 32U; // 向下对齐到 32B
    if (tileBytes == 0) tileBytes = 32U;
    tileDataNum = static_cast<uint32_t>(tileBytes / typeLength);
    if (dim == 2 && sLength > 0) {
        // 再保证行对齐
        tileDataNum = (tileDataNum / sLength) * sLength;
        if (tileDataNum == 0) tileDataNum = sLength;
    }
    // 计算 tileDataNum
    // uint64_t availableUB = (ubSize > tmpSize) ? (ubSize - tmpSize) : 0;
    // uint64_t bytesPerElementAllBuf = BUFFER_NUM * typeLength * (1 + num);
    // uint32_t tileDataNum = (bytesPerElementAllBuf > 0) ? (availableUB / bytesPerElementAllBuf) : 0;

    // if (tileDataNum == 0) {
    //     OP_LOGE(context, "UB not enough for even 1 element after tmpSize reservation");
    //     return ge::GRAPH_FAILED;
    // }
    
    // // 对齐和约束 tileDataNum
    // if (dim == 2 && sLength > 0) {
    //     tileDataNum = (tileDataNum / sLength) * sLength;
    //     if (tileDataNum == 0) tileDataNum = sLength;
    // }
    // tileDataNum = (tileDataNum / BLOCK_SIZE) * BLOCK_SIZE; // 32B align
    // if (tileDataNum == 0) tileDataNum = BLOCK_SIZE;

    // 重新计算分片
    auto calculate_tiling = [&](uint32_t core_data_num) {
        if (core_data_num == 0) return std::make_pair(0U, 0U);
        if (core_data_num <= tileDataNum) {
            return std::make_pair(1U, core_data_num); // 1个tile，尾部大小就是全部
        }
        uint32_t num_tiles = core_data_num / tileDataNum;
        uint32_t tail_data = core_data_num % tileDataNum;
        if (tail_data == 0) {
            tail_data = tileDataNum; // 最后一片是完整的
        } else {
            num_tiles++; // 包含不完整的尾片
        }
        return std::make_pair(num_tiles, tail_data);
    };

    auto small_tiling = calculate_tiling(smallCoreDataNum);
    auto big_tiling = calculate_tiling(bigCoreDataNum);

    // 写回 tiling data
    tiling->smallCoreDataNum = static_cast<int64_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<int64_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(small_tiling.first);
    tiling->smallTailDataNum = static_cast<int64_t>(small_tiling.second);
    tiling->finalBigTileNum = static_cast<int64_t>(big_tiling.first);
    tiling->bigTailDataNum = static_cast<int64_t>(big_tiling.second);
    tiling->tailBlockNum = static_cast<int64_t>(tailBlockNum);

    tiling->tmpSize = static_cast<int64_t>(tmpSize);
    tiling->totalLength = static_cast<int64_t>(totalIdx);
    tiling->isReuseSource = static_cast<int64_t>(isReuseSource);
    tiling->axis = static_cast<int64_t>(axis);
    tiling->num = static_cast<int64_t>(num);
    tiling->bLength = static_cast<int64_t>(bLength);
    tiling->dim = static_cast<int64_t>(dim);
    tiling->sLength = static_cast<int64_t>(sLength);
    // // ub-based tileBlockNum guard (避免为0)
    // uint32_t ubDataNumber = (inputBytes == 1ULL) ? 5U : 3U;
    // uint64_t tmp = (ubSize / BLOCK_SIZE / BUFFER_NUM);
    // uint32_t tileBlockNum = 1U;
    // if (tmp > 0) {
    //     uint64_t tb = tmp / ubDataNumber;
    //     tileBlockNum = (tb == 0) ? 1U : static_cast<uint32_t>(tb);
    // }

    // // 每个 tile 包含的元素数（至少 1）
    // uint32_t tileDataNum = static_cast<uint32_t>((static_cast<uint64_t>(tileBlockNum) * BLOCK_SIZE) / inputBytes);
    // if (tileDataNum == 0U) tileDataNum = 1U;

    // // 总 block 数（向上取整）
    // uint64_t blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    // uint64_t coreNum64 = static_cast<uint64_t>(coreNum);
    // if (coreNum64 > blocksTotal) coreNum64 = blocksTotal;
    // if (coreNum64 == 0ULL) coreNum64 = 1ULL; // 最少 1 core
    // uint32_t finalCoreNum = static_cast<uint32_t>(coreNum64);

    // uint64_t everyCoreInputBlockNum = blocksTotal / coreNum64; // 基本块数
    // uint32_t tailBlockNum = static_cast<uint32_t>(blocksTotal % coreNum64); // 前 tailBlockNum 个核是 big-core

    // // small-core 数量（元素）
    // uint64_t smallCoreDataNum_u = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
    // if (smallCoreDataNum_u > static_cast<uint64_t>(totalIdx)) {smallCoreDataNum_u = totalIdx;}
    // uint32_t smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum_u);

    // uint32_t smallTileNum = static_cast<uint32_t>(everyCoreInputBlockNum / static_cast<uint64_t>(tileBlockNum));
    // uint32_t finalSmallTileNum = ((everyCoreInputBlockNum % tileBlockNum) == 0) ? smallTileNum : (smallTileNum + 1);
    // int64_t smallTailDataNum_i = static_cast<int64_t>(smallCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(smallTileNum);
    // uint32_t smallTailDataNum = (smallTailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(smallTailDataNum_i);

    // // big-core（每个多一个 block）
    // uint64_t bigEveryCoreBlockNum = everyCoreInputBlockNum + 1ULL;
    // uint64_t bigCoreDataNum_u = bigEveryCoreBlockNum * BLOCK_SIZE / inputBytes;
    // // 修改: 如果计算出的数据量大于总数据量，则使用总数据量
    // if (bigCoreDataNum_u > static_cast<uint64_t>(totalIdx)) {bigCoreDataNum_u = totalIdx;}
    // uint32_t bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum_u);
    // uint32_t bigTileNum = static_cast<uint32_t>(bigEveryCoreBlockNum / static_cast<uint64_t>(tileBlockNum));
    // uint32_t finalBigTileNum = ((bigEveryCoreBlockNum % tileBlockNum) == 0) ? bigTileNum : (bigTileNum + 1);
    // int64_t bigTailDataNum_i = static_cast<int64_t>(bigCoreDataNum) - static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(bigTileNum);
    // uint32_t bigTailDataNum = (bigTailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(bigTailDataNum_i);

    // // 设置broadcast预留/申请临时空间以及形状参数
    // const gert::RuntimeAttrs *broadcastattrs = context->GetAttrs();
    // const uint32_t bufferMode = *(broadcastattrs->GetAttrPointer<uint32_t>(0));
    // const uint32_t dim = *(broadcastattrs->GetAttrPointer<uint32_t>(1));
    // const uint32_t isReuseSource = *(broadcastattrs->GetAttrPointer<uint32_t>(2));
    // const uint32_t axis = *(broadcastattrs->GetAttrPointer<uint32_t>(3));
    // const uint32_t num = *(broadcastattrs->GetAttrPointer<uint32_t>(4));
    // uint32_t totalLength = context->GetInputShape(0)->GetOriginShape().GetShapeSize();
    // auto dt = context->GetInputDesc(0)->GetDataType();
    // uint32_t dtypesize;
    // if (dt == ge::DT_FLOAT16) {
    //     dtypesize = 2;
    // } else {
    //     dtypesize = 4;
    // }
    // const gert::StorageShape *src_shape = context->GetInputShape(0);
    // uint32_t bLength;
    // uint32_t sLength;
    // ge::Shape inputShape;
    // ge::Shape outputShape;
    // if (dim == 1) {
    //     bLength = src_shape->GetStorageShape().GetDim(0);
    //     sLength = 1;                    // 新增
    //     std::vector<int64_t> inputShapeDim = {1};
    //     inputShape = ge::Shape(inputShapeDim);
    //     std::vector<int64_t> outputShapeDim = {num};
    //     outputShape = ge::Shape(outputShapeDim);
    // } else {
    //     bLength = src_shape->GetStorageShape().GetDim(0);
    //     sLength = src_shape->GetStorageShape().GetDim(1);
    //     std::vector<int64_t> inputShapeDim = {bLength, sLength};
    //     inputShape = ge::Shape(inputShapeDim);
    //     if (axis == 0) {
    //         std::vector<int64_t> outputShapeDim = {bLength * num, sLength};
    //         outputShape = ge::Shape(outputShapeDim);
    //     } else {
    //         std::vector<int64_t> outputShapeDim = {bLength, sLength * num};
    //         outputShape = ge::Shape(outputShapeDim);
    //     }
    // }
    // uint32_t tmpSize;
    // uint32_t maxsize = 0;
    // uint32_t minsize = 0;
    // auto platformInfo = context->GetPlatformInfo();
    // auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    // if (isReuseSource == 0) {
    //     AscendC::GetBroadCastMaxMinTmpSize(ascendcPlatform, inputShape, outputShape, dtypesize, false, maxsize, minsize);
    // } else {
    //     AscendC::GetBroadCastMaxMinTmpSize(ascendcPlatform, inputShape, outputShape, dtypesize, true, maxsize, minsize);
    // }
    // if (bufferMode == 0) {
    //     tmpSize = 0;
    // } else if (bufferMode == 1) {
    //     tmpSize = minsize;
    // } else if (bufferMode == 2) {
    //     tmpSize = maxsize;
    // } else {
    //     tmpSize = (maxsize + minsize) / 2;
    // }

    // // write back
    // tiling->smallCoreDataNum = static_cast<int64_t>(smallCoreDataNum);
    // tiling->bigCoreDataNum = static_cast<int64_t>(bigCoreDataNum);
    // tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    // tiling->smallTailDataNum = static_cast<int64_t>(smallTailDataNum);
    // tiling->bigTailDataNum = static_cast<int64_t>(bigTailDataNum);
    // tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    // tiling->finalBigTileNum = static_cast<int64_t>(finalBigTileNum);
    // tiling->tailBlockNum = static_cast<int64_t>(tailBlockNum);


    // // new broadcast tiling data
    // tiling->tmpSize = static_cast<int64_t>(tmpSize);
    // tiling->totalLength = static_cast<int64_t>(totalLength);
    // tiling->isReuseSource = static_cast<int64_t>(isReuseSource);
    // tiling->axis = static_cast<int64_t>(axis);
    // tiling->num = static_cast<int64_t>(num);
    // tiling->bLength = static_cast<int64_t>(bLength);
    // tiling->dim = static_cast<int64_t>(dim);
    // tiling->sLength = static_cast<int64_t>(sLength);

    context->SetBlockDim(finalCoreNum);

    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);        
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}


static ge::graphStatus TilingParseForBroadcastV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(BroadcastV2).Tiling(BroadcastV2TilingFunc).TilingParse<BroadcastV2CompileInfo>(TilingParseForBroadcastV2);
} // namespace optiling
