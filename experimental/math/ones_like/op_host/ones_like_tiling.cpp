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
 * \file ones_like_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "experimental/math/ones_like/op_kernel/ones_like_tiling_data.h"
#include "experimental/math/ones_like/op_kernel/ones_like_tiling_key.h"

#define MIN(x, y) ((x) < (y) ? (x) : (y))

namespace optiling {

using namespace Ops::Math::OpTiling;

struct OnesLikeCompileInfo {};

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
    // 获取输入shape信息
    // auto inputX = context->GetInputShape(0);
    // OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    // 如果输入shape 是标量 转换为{1}，否则保持原 shape 不变
    // auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    int dim_num = outShapeY.GetDimNum();
    totalIdx = 1;
    for(int i = 0; i < dim_num; i++){
        totalIdx *= outShapeY.GetDim(i);
    }

    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_UINT8,
                                                   ge::DT_INT8,  ge::DT_BF16,    ge::DT_BOOL};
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
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(
        1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static uint32_t GetDataTypeSize(ge::DataType dt)
{
    int size = 0;
    switch (dt) {
        case ge::DT_FLOAT:
        case ge::DT_INT32:
            size = 4;
            break;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            size = 2;
            break;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            size = 1;
            break;
        default:
            break;
    }
    return size;
}

// tiling 分发入口
static ge::graphStatus OnesLikeTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    // 2、获取shape、属性信息
    int64_t totalIdx;
    ge::DataType dataType;
    // OP_LOGE(context, "dataType:%d\n",(uint32_t)dataType);

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);
    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    OnesLikeTilingData* tiling = context->GetTilingData<OnesLikeTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(OnesLikeTilingData), 0, sizeof(OnesLikeTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // 5、计算tiling信息
    int block_num = coreNum;
    int typeByte = GetDataTypeSize(dataType);
    if (totalIdx * typeByte  < 4 * 1024 * coreNum) {
        block_num = (totalIdx * typeByte + 4096-1)/4096;
    }
    uint32_t max_tile_len = ubSize / typeByte / 2;
    uint32_t block_size = totalIdx / block_num;

    tiling->formerNum = (totalIdx % block_num) == 0 ? block_num : (totalIdx % block_num);
    tiling->tailNum = block_num - tiling->formerNum;
    tiling->tailLength = block_size;
    tiling->formerLength = block_size + (tiling->tailNum == 0 ? 0 : 1);

    tiling->formerTileLength = MIN(max_tile_len, tiling->formerLength);
    tiling->formerTileNum = (tiling->formerLength + tiling->formerTileLength - 1) / tiling->formerTileLength;
    tiling->formerLastTileLength = tiling->formerLength - (tiling->formerTileNum - 1) * tiling->formerTileLength;

    tiling->tailTileLength = MIN(max_tile_len, tiling->tailLength);
    tiling->tailTileNum = (tiling->tailLength + tiling->tailTileLength - 1) / tiling->tailTileLength;
    tiling->tailLastTileLength = tiling->tailLength - (tiling->tailTileNum - 1) * tiling->tailTileLength;

    // OP_LOGE(context, "block_num = %d", block_num);
    // OP_LOGE(context, "max_tile_len = %d", max_tile_len);
    // OP_LOGE(context, "block_size = %d", block_size);
    // OP_LOGE(context, "formerNum = %d, tailNum = %d", tiling->formerNum, tiling->tailNum);
    // OP_LOGE(context, "formerLength = %d, tailLength = %d", tiling->formerLength, tiling->tailLength);
    // OP_LOGE(context, "formerTileNum = %d, tailTileNum = %d", tiling->formerTileNum, tiling->tailTileNum);
    // OP_LOGE(context, "formerTileLength = %d, tailTileLength = %d", tiling->formerTileLength, tiling->tailTileLength);
    // OP_LOGE(context, "formerLastTileLength = %d, tailLastTileLength = %d", tiling->formerLastTileLength, tiling->tailLastTileLength);

    context->SetBlockDim(block_num);
    uint64_t tilingKey = 0;
    // 区分dtype走不同得tiling key分支.
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_INT32) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_UINT8) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_2);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_INT8) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_3);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_4);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_5);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_BOOL) {
        tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_6);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForOnesLike([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(OnesLike).Tiling(OnesLikeTilingFunc).TilingParse<OnesLikeCompileInfo>(TilingParseForOnesLike);
} // namespace optiling
