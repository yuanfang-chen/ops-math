/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hard_swish_tiling_arch32.h"
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "graph/utils/type_utils.h"

namespace optiling {

using namespace Ops::Math::OpTiling;

constexpr uint32_t BLOCK_SIZE = 512U;
constexpr uint32_t UB_DATA_NUM = 10U;
constexpr uint32_t MIN_ELEM_PER_CORE = 512U;

static ge::graphStatus TilingParseForHardSwish(gert::TilingParseContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        size_t* currentWorkspace = context->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
        currentWorkspace[0] = sysWorkspaceSize;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HardSwishTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    HardSwishTilingData* tiling = context->GetTilingData<HardSwishTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        coreNum = ascendcPlatform.GetCoreNum();
    }
    
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is %ld", coreNum), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is %lu", ubSize), return ge::GRAPH_FAILED);

    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    uint64_t inputNum = inputShape->GetStorageShape().GetShapeSize();

    OP_CHECK_IF(inputNum == 0, OP_LOGE(context, "inputNum is 0"), return ge::GRAPH_FAILED);

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    uint64_t inputBytes = typeLength / 8;

    uint64_t tileBlockNum = (ubSize / BLOCK_SIZE) / UB_DATA_NUM;
    uint64_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;

    if (inputNum <= MIN_ELEM_PER_CORE) {
        coreNum = 1;
    } else {
        uint64_t maxAllowedCores = inputNum / MIN_ELEM_PER_CORE;
        if (static_cast<uint64_t>(coreNum) > maxAllowedCores) {
            coreNum = static_cast<int64_t>(maxAllowedCores);
        }
    }

    tiling->totalLength = inputNum;
    tiling->blockDim = static_cast<uint32_t>(coreNum);
    tiling->tileDataNum = static_cast<uint32_t>(tileDataNum);
    tiling->tileNum = static_cast<uint32_t>((inputNum + tileDataNum - 1) / tileDataNum);

    context->SetTilingKey(0);
    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HardSwish).Tiling(HardSwishTilingFunc).TilingParse<HardSwishCompileInfo>(TilingParseForHardSwish);

} // namespace optiling
