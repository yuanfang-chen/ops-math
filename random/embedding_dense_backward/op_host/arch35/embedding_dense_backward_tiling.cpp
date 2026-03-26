/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_backward_tiling.cpp
 * \brief embedding_dense_backward tiling implementation
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/embedding_dense_backward_tiling_data.h"
#include "../../op_kernel/arch35/embedding_dense_backward_tiling_key.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int32_t FEATURES_PER_CORE = 32;  // 每个核处理的最少特征维度
constexpr int32_t MAX_CORE_NUM = 40;       // ascend950 AI Core 数量
constexpr int32_t THREAD_NUM = 1024;       // 默认线程数

struct EmbeddingDenseBackwardCompileInfo {};

// 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取属性，shape信息
static ge::graphStatus GetShapeAttrsInfo(
    gert::TilingContext* context,
    int64_t& numIndices,
    int64_t& embeddingDim,
    int64_t& numWeights,
    int64_t& paddingIdx,
    ge::DataType& dataType)
{
    // 获取 grad 输入 shape
    auto gradShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    auto gradStorageShape = gradShape->GetStorageShape();
    
    // grad shape 应该是 [num_indices, embedding_dim]
    if (gradStorageShape.GetDimNum() != 2) {
        OP_LOGE(context, "grad shape dim should be 2, but got %zu", gradStorageShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    numIndices = gradStorageShape.GetDim(0);
    embeddingDim = gradStorageShape.GetDim(1);

    // 获取 indices 输入 shape
    auto indicesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    auto indicesStorageShape = indicesShape->GetStorageShape();
    
    // indices shape 应该是 [num_indices]
    if (indicesStorageShape.GetDimNum() != 1) {
        OP_LOGE(context, "indices shape dim should be 1, but got %zu", indicesStorageShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    if (indicesStorageShape.GetDim(0) != numIndices) {
        OP_LOGE(context, "indices shape[0] should equal to num_indices");
        return ge::GRAPH_FAILED;
    }

    // 获取属性
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    
    // num_weights 属性
    auto numWeightsAttr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, numWeightsAttr);
    numWeights = *numWeightsAttr;
    
    // padding_idx 属性
    auto paddingIdxAttr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, paddingIdxAttr);
    paddingIdx = *paddingIdxAttr;

    // dtype 校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "unsupported dtype");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus EmbeddingDenseBackwardTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、获取 shape、属性信息
    int64_t numIndices;
    int64_t embeddingDim;
    int64_t numWeights;
    int64_t paddingIdx;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, numIndices, embeddingDim, numWeights, paddingIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3、获取 WorkspaceSize 信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置 tiling 信息
    EmbeddingDenseBackwardTilingData* tiling = context->GetTilingData<EmbeddingDenseBackwardTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(EmbeddingDenseBackwardTilingData), 0, sizeof(EmbeddingDenseBackwardTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    // 基本参数
    tiling->numIndices = static_cast<int32_t>(numIndices);
    tiling->embeddingDim = static_cast<int32_t>(embeddingDim);
    tiling->numWeights = static_cast<int32_t>(numWeights);
    tiling->paddingIdx = static_cast<int32_t>(paddingIdx);

    // 核数计算（按特征维度切分）
    int32_t needCoreNum = (embeddingDim + FEATURES_PER_CORE - 1) / FEATURES_PER_CORE;
    needCoreNum = std::min(needCoreNum, static_cast<int32_t>(coreNum));
    needCoreNum = std::min(needCoreNum, MAX_CORE_NUM);
    tiling->needCoreNum = needCoreNum;

    // 每核特征维度
    tiling->perCoreFeatures = FEATURES_PER_CORE;
    tiling->lastCoreFeatures = static_cast<int32_t>(embeddingDim) - FEATURES_PER_CORE * (needCoreNum - 1);
    if (tiling->lastCoreFeatures <= 0) {
        tiling->lastCoreFeatures = FEATURES_PER_CORE;
    }

    // 线程数
    tiling->threadNum = THREAD_NUM;

    context->SetBlockDim(needCoreNum);

    // 设置 tiling key
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP32);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(EMBEDDING_DENSE_BACKWARD_TPL_SCH_MODE_FP16);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForEmbeddingDenseBackward([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling 注册入口
IMPL_OP_OPTILING(EmbeddingDenseBackward)
    .Tiling(EmbeddingDenseBackwardTilingFunc)
    .TilingParse<EmbeddingDenseBackwardCompileInfo>(TilingParseForEmbeddingDenseBackward);

} // namespace optiling
