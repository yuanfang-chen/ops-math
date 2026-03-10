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
 * \file my_apply_adam_w_v2_tiling.cpp
 * \brief Tiling strategy for my_apply_adam_w_v2 operator using CANN standard macros
 */

#include "my_apply_adam_w_v2_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

namespace optiling {

static int64_t CeilDiv(int64_t a, int64_t b) {
    if (b <= 0) return 0;
    return (a + b - 1) / b;
}

static ge::graphStatus MyApplyAdamWV2TilingFunc(gert::TilingContext* context)
{
    OP_LOGD("MyApplyAdamWV2", "Enter MyApplyAdamWV2TilingFunc");
    
    if (context == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "platformInfo is nullptr");
        return ge::GRAPH_FAILED;
    }
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    
    if (coreNum <= 0) {
        coreNum = ascendcPlatform.GetCoreNum();
    }
    if (coreNum <= 0) {
        coreNum = 1;
    }
    if (ubSize <= 0) {
        ubSize = 256 * 1024;
    }
    
    auto varShape = context->GetInputShape(0);
    if (varShape == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "var shape is null");
        return ge::GRAPH_FAILED;
    }
    
    auto storageShape = varShape->GetStorageShape();
    int64_t totalNum = storageShape.GetShapeSize();
    if (totalNum <= 0) {
        OP_LOGE("MyApplyAdamWV2", "totalNum is invalid: %ld", totalNum);
        return ge::GRAPH_FAILED;
    }
    
    auto varDesc = context->GetInputDesc(0);
    if (varDesc == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "var desc is null");
        return ge::GRAPH_FAILED;
    }
    ge::DataType dataType = varDesc->GetDataType();
    
    int64_t dtypeSize = 4;  // float32
    if (dataType == ge::DT_FLOAT16) {
        dtypeSize = 2;
    } else if (dataType == ge::DT_BF16) {
        dtypeSize = 2;
    }
    
    int64_t blockFactor = CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = CeilDiv(totalNum, blockFactor);
    
    int64_t bufferCount = 8;
    int64_t ubAvailable = static_cast<int64_t>(ubSize * 0.8);
    int64_t ubBlockSize = ubAvailable / (bufferCount * dtypeSize);
    int64_t alignSize = 32 / dtypeSize;
    int64_t ubFactor = ((ubBlockSize / alignSize) * alignSize);
    ubFactor = std::max(ubFactor, static_cast<int64_t>(256));
    ubFactor = std::min(ubFactor, blockFactor);
    
    int64_t tilingKey = TILING_KEY_FP32;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = TILING_KEY_FP16;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = TILING_KEY_BF16;
    }
    
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(tilingKey);
    
    MyApplyAdamWV2TilingData tilingData;
    tilingData.set_totalNum(totalNum);
    tilingData.set_usedCoreNum(usedCoreNum);
    tilingData.set_blockFactor(blockFactor);
    tilingData.set_ubFactor(ubFactor);
    tilingData.set_lr(0.001f);
    tilingData.set_beta1(0.9f);
    tilingData.set_beta2(0.999f);
    tilingData.set_epsilon(1e-8f);
    tilingData.set_weightDecay(0.01f);
    tilingData.set_amsgrad(0);
    tilingData.set_maximize(0);
    tilingData.set_tilingKey(tilingKey);
    
    auto rawTiling = context->GetRawTilingData();
    if (rawTiling != nullptr) {
        tilingData.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
        rawTiling->SetDataSize(tilingData.GetDataSize());
    }
    
    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    if (workspaceSizes != nullptr) {
        workspaceSizes[0] = 16 * 1024 * 1024;
    }
    
    OP_LOGD("MyApplyAdamWV2", "Tiling SUCCESS: totalNum=%ld, usedCoreNum=%ld, blockFactor=%ld, ubFactor=%ld, tilingKey=%ld",
             totalNum, usedCoreNum, blockFactor, ubFactor, tilingKey);
    
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForMyApplyAdamWV2(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<MyApplyAdamWV2CompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "GetCompiledInfo failed");
        return ge::GRAPH_FAILED;
    }
    
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "GetPlatformInfo failed");
        return ge::GRAPH_FAILED;
    }
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    
    OP_LOGD("MyApplyAdamWV2", "TilingPrepareForMyApplyAdamWV2: coreNum=%lu, ubSize=%lu",
             compileInfoPtr->coreNum, compileInfoPtr->ubSize);
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyApplyAdamWV2)
    .Tiling(MyApplyAdamWV2TilingFunc)
    .TilingParse<MyApplyAdamWV2CompileInfo>(TilingPrepareForMyApplyAdamWV2);

}  // namespace optiling
