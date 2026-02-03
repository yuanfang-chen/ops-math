/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file block_copy_tiling_arch.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "block_copy_tiling_arch35.h"
#include "../../op_kernel/block_copy_tiling_data.h"

namespace optiling {
    
// tiling 分发入口
static ge::graphStatus BlockCopyTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Start BlockCopyTilingFunc");

    uint32_t blockCount = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetDim(0));
    uint32_t sourceCount = static_cast<uint32_t>(context->GetInputShape(2)->GetOriginShape().GetDim(0));
    uint32_t destinationCount = static_cast<uint32_t>(context->GetInputShape(3)->GetOriginShape().GetDim(0));
    uint32_t cumSumCount = static_cast<uint32_t>(context->GetInputShape(4)->GetOriginShape().GetDim(0));
    // kv shape [#B, B, head, DIM]
    uint32_t blockSize = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetDim(1));
    uint32_t numHead = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetDim(2)); 
    uint32_t headSizeK = static_cast<uint32_t>(context->GetInputShape(0)->GetOriginShape().GetDim(3)); 
    uint32_t headSizeV = static_cast<uint32_t>(context->GetInputShape(1)->GetOriginShape().GetDim(3)); 

    OP_CHECK_IF(sourceCount != cumSumCount, OP_LOGE(context->GetNodeName(),"src&cum's shape must be same "), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Get BlockCopyTiling InputShape");

    // 设置TilingData信息
    BlockCopyTilingData* tilingDataPtr = context->GetTilingData<BlockCopyTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingDataPtr);
    OP_CHECK_IF(
        memset_s(tilingDataPtr, sizeof(BlockCopyTilingData), 0, sizeof(BlockCopyTilingData)) != EOK,
        OP_LOGE(context->GetNodeName(), "set tiling data error"), 
        return ge::GRAPH_FAILED);
    
    OP_LOGD(context->GetNodeName(), "Get BlockCopyTiling BlockCopyTilingData ptr!");
    
    tilingDataPtr->blockSize = blockSize;
    tilingDataPtr->numHead = numHead;
    tilingDataPtr->headSizeK = headSizeK;
    tilingDataPtr->headSizeV = headSizeV;
    tilingDataPtr->blockCount = blockCount;
    tilingDataPtr->sourceCount = sourceCount;
    tilingDataPtr->destinationCount = destinationCount;

    auto launchParam0 = context->GetInputDesc(0);
    ge::DataType inDtype = launchParam0->GetDataType();
    uint32_t typeByte = static_cast<uint32_t>(GetSizeByDataType(inDtype));
    tilingDataPtr->typeByte = typeByte;

    uint32_t tilingKey = TILING_DTYPE_IDX * typeByte;

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint64_t maxCore = static_cast<uint64_t>(ascendcPlatform.GetCoreNumAiv());
    uint32_t actualCore = destinationCount < maxCore ? destinationCount : maxCore;

    tilingDataPtr->blockDim = actualCore;

    tilingDataPtr->perCoreCopyCount = destinationCount / actualCore;
    tilingDataPtr->tailCoreCopyCount = destinationCount % actualCore;

    OP_LOGD(context->GetNodeName(), "blockCount: %u, sourceCount: %u, destinationCount: %u", blockCount, sourceCount, destinationCount);

    context->SetBlockDim(actualCore);
    context->SetTilingKey(tilingKey);

    OP_LOGD(context->GetNodeName(), "Set BlockCopyTiling Done!");

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBlockCopy(gert::TilingParseContext* context)
{
    // 1.1获取环境信息
    auto compileInfo = context->GetCompiledInfo<BlockCopyCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    // 1.2获取可用核数
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    // 1,3获取UB大小
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(BlockCopy).Tiling(BlockCopyTilingFunc).TilingParse<BlockCopyCompileInfo>(TilingParseForBlockCopy);
} // namespace optiling
