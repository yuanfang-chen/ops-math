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
 * \file my_apply_adam_w_tiling_arch35.cpp
 * \brief my_apply_adam_w_tiling source file
 */

#include <graph/utils/type_utils.h>
#include "my_apply_adam_w_tiling_arch35.h"
#include "log/log.h"

namespace optiling {
using namespace AscendC;
using namespace ge;

constexpr static uint64_t MY_APPLY_ADAM_W_COMMON_TILING_PRIORITY = 0;

struct MyApplyAdamWTilingData {
    int64_t totalLength;
    int64_t tileNum;
};

ge::graphStatus MyApplyAdamWTiling::GetShapeAttrsInfo() {
    return ge::GRAPH_SUCCESS;
}

bool MyApplyAdamWTiling::IsCapable() {
    return true;
}

ge::graphStatus MyApplyAdamWTiling::DoOpTiling() {
    auto inputVarDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputVarDesc);
    ge::DataType varDtype = inputVarDesc->GetDataType();

    auto varShape = context_->GetInputShape(0)->GetStorageShape();
    int64_t totalLength = static_cast<int64_t>(varShape.GetShapeSize());

    OP_LOGI("MyApplyAdamWTiling", "totalLength = %ld, dtype = %d", totalLength, varDtype);

    auto compileInfo = context_->GetCompileInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);

    // Calculate block dimension
    uint32_t coreNum = 1;
    uint64_t ubSize = 256 * 1024; // 256KB default UB size
    
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = ubSizePlatform;
        coreNum = ascendcPlatform.GetCoreNumAiv();
    }

    // Minimum elements per core
    constexpr uint64_t MIN_ELEMENTS_PER_CORE = 1024;
    uint64_t neededCores = (totalLength + MIN_ELEMENTS_PER_CORE - 1) / MIN_ELEMENTS_PER_CORE;
    uint32_t blockDim = static_cast<uint32_t>(std::min(neededCores, static_cast<uint64_t>(coreNum)));
    if (blockDim == 0) {
        blockDim = 1;
    }

    // Calculate tile number
    // UB usage: 4 inputs + 3 outputs + 8 temporaries = 15 buffers, double buffered = 30
    constexpr uint32_t BUFFER_COUNT = 15;
    constexpr uint32_t DOUBLE_BUFFER = 2;
    uint64_t availableUbPerTile = ubSize / (BUFFER_COUNT * DOUBLE_BUFFER);
    
    uint32_t elementSize = (varDtype == ge::DT_FLOAT) ? sizeof(float) :
                           (varDtype == ge::DT_FLOAT16) ? sizeof(short) : sizeof(short);
    uint32_t maxElementsPerTile = static_cast<uint32_t>(availableUbPerTile / elementSize);
    
    uint64_t blockLength = totalLength / blockDim;
    uint32_t tileNum = static_cast<uint32_t>((blockLength + maxElementsPerTile - 1) / maxElementsPerTile);
    tileNum = std::max(1U, std::min(tileNum, 16U));

    OP_LOGI("MyApplyAdamWTiling", "blockDim=%u, tileNum=%u, blockLength=%lu", 
             blockDim, tileNum, blockLength);

    // Set TilingData
    auto* tilingData = context_->GetTilingData<MyApplyAdamWTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    tilingData->totalLength = totalLength;
    tilingData->tileNum = tileNum;

    // Set block dimension
    context_->SetBlockDim(blockDim);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::DoLibApiTiling() {
    return ge::GRAPH_SUCCESS;
}

uint64_t MyApplyAdamWTiling::GetTilingKey() const {
    return tilingKey_;
}

ge::graphStatus MyApplyAdamWTiling::GetWorkspaceSize() {
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::PostTiling() {
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyApplyAdamWTiling::GetPlatformInfo() {
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForMyApplyAdamW(gert::TilingContext* context) {
    OP_LOGD("MyApplyAdamWTiling", "Enter TilingForMyApplyAdamW");
    if (context == nullptr) {
        OP_LOGE("MyApplyAdamWTiling", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context, "Enter ascendc MyApplyAdamWTiling");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForMyApplyAdamW([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyApplyAdamW).Tiling(TilingForMyApplyAdamW);

}  // namespace optiling
