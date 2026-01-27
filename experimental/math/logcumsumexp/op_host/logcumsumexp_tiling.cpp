/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file logcumsumexp_tiling.cpp
 * \brief Logcumsumexp tiling implementation
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/logcumsumexp_tiling_data.h"
#include "../op_kernel/logcumsumexp_tiling_key.h"

namespace optiling {
    using namespace Ops::Math::OpTiling;

struct LogcumsumexpCompileInfo {};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LogcumsumexpTilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* input_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);

    int dim_num = input_shape->GetStorageShape().GetDimNum();
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    int dim = *attrs->GetAttrPointer<int>(0);
    uint32_t length = input_shape->GetStorageShape().GetDim(dim);
    uint32_t batch_size = 1;
    uint32_t batch_size_vec = 1;
    for (int i = 0; i < dim; i++) {
        batch_size *= input_shape->GetStorageShape().GetDim(i);
    }
    for (int i = dim + 1; i < dim_num; i++) {
        batch_size_vec *= input_shape->GetStorageShape().GetDim(i);
    }

    LogcumsumexpTilingData* tiling = context->GetTilingData<LogcumsumexpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(LogcumsumexpTilingData), 0, sizeof(LogcumsumexpTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->length = length;
    tiling->batch_size = batch_size;
    tiling->batch_size_vec = batch_size_vec;

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    uint32_t tilingKey = 0;
    if (dim == dim_num - 1) {
        tilingKey = 0;
    } else {
        tilingKey = 1;
    }

    context->SetTilingKey(tilingKey);

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    context->SetBlockDim(20);

    OP_LOGD(context, "LogcumsumexpTilingFunc: length=%u, batch_size=%u, batch_size_vec=%u, tilingKey=%u",
             length, batch_size, batch_size_vec, tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogcumsumexp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Logcumsumexp).Tiling(LogcumsumexpTilingFunc).TilingParse<LogcumsumexpCompileInfo>(TilingParseForLogcumsumexp);
} // namespace optiling
