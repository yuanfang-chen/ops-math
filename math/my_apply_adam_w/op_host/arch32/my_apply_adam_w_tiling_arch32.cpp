/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. Do not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w_tiling_arch32.cpp
 * \brief MyApplyAdamW tiling implementation for arch32 (Ascend910B A2 architecture)
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "my_apply_adam_w_tiling_arch32.h"
#include "../my_apply_adam_w_tiling.h"
#include "op_host/tiling_util.h"

using namespace ge;

namespace optiling {

constexpr uint64_t WORK_SPACE_SIZE = 32 * 1024 * 1024;

static ge::graphStatus TilingPrepare4MyApplyAdamWArch32(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<MyApplyAdamWCompileInfoArch32>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    compileInfo->isRegbase = (Ops::Math::OpTiling::IsRegbaseSocVersion(context)) ? true : false;
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0 || compileInfo->ubSize <= 0),
        OP_LOGE(
            context, "MyApplyAdamW GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%ld.",
            compileInfo->totalCoreNum, compileInfo->ubSize),
        return ge::GRAPH_FAILED);
    OP_LOGD(context, "Get totalCoreNum:%d, ubSize:%ld", compileInfo->totalCoreNum, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

static int64_t GetDTypeIndicator(ge::DataType dtype)
{
    if (dtype == ge::DataType::DT_FLOAT16) {
        return DTYPE_FP16;
    } else if (dtype == ge::DataType::DT_FLOAT) {
        return DTYPE_FP32;
    } else if (dtype == ge::DataType::DT_BF16) {
        return DTYPE_BF16;
    }
    return DTYPE_FP32;
}

static int64_t CalcTilingKey(int64_t totalNum, int64_t dtypeIndicator)
{
    int64_t scaleKey;
    if (totalNum < 1024) {
        scaleKey = 0;
    } else if (totalNum < 1048576) {
        scaleKey = 3;
    } else {
        scaleKey = 6;
    }
    return scaleKey + dtypeIndicator;
}

static ge::graphStatus MyApplyAdamWTilingArch32(gert::TilingContext* tilingContext)
{
    OP_CHECK_IF(tilingContext == nullptr, OP_LOGE("MyApplyAdamWTiling", "tiling context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(tilingContext, "Entering MyApplyAdamWTilingArch32");

    auto compileInfo = reinterpret_cast<const MyApplyAdamWCompileInfoArch32*>(tilingContext->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);

    auto tempInputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_IF(tempInputDesc == nullptr, OP_LOGE(tilingContext, "InputDesc == nullptr"), return ge::GRAPH_FAILED);

    const gert::StorageShape* shape = tilingContext->GetInputShape(0);
    OP_CHECK_IF(shape == nullptr, OP_LOGE(tilingContext, "InputShape == nullptr"), return ge::GRAPH_FAILED);

    int64_t totalNum = shape->GetStorageShape().GetStorageShape().GetShapeSize();

    int64_t dtypeIndicator = GetDTypeIndicator(tempInputDesc->GetDataType());
    int64_t typeSize = (dtypeIndicator == DTYPE_FP32) ? 4 : 2;

    int64_t usedCoreNum = std::min(compileInfo->totalCoreNum, totalNum / 1024 + 1);
    if (usedCoreNum < 1) usedCoreNum = 1;
    if (usedCoreNum > compileInfo->totalCoreNum) usedCoreNum = compileInfo->totalCoreNum;

    int64_t blockFactor = (totalNum + usedCoreNum - 1) / usedCoreNum;
    blockFactor = ((blockFactor + 31) / 32) * 32;

    int64_t ubAvailable = compileInfo->ubSize - 8192;
    int64_t bufferCount = 6;
    int64_t maxElementsSingleBuffer = (ubAvailable / bufferCount / typeSize) & ~63;
    if (maxElementsSingleBuffer < 128) maxElementsSingleBuffer = 128;
    int64_t ubFactor = maxElementsSingleBuffer;

    auto rawTilingData = tilingContext->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, rawTilingData);

    MyApplyAdamWTilingData* tilingData = reinterpret_cast<MyApplyAdamWTilingData*>(rawTilingData->GetData());
    tilingData->totalNum = totalNum;
    tilingData->blockFactor = blockFactor;
    tilingData->ubFactor = ubFactor;
    tilingData->dataType = dtypeIndicator;
    tilingData->tilingKey = CalcTilingKey(totalNum, dtypeIndicator);

    auto attrs = tilingContext->GetAttrs();
    if (attrs != nullptr) {
        tilingData->lr = attrs->GetAttrValue<float>("lr", 0);
        tilingData->beta1 = attrs->GetAttrValue<float>("beta1", 0.9f);
        tilingData->beta2 = attrs->GetAttrValue<float>("beta2", 0.999f);
        tilingData->epsilon = attrs->GetAttrValue<float>("epsilon", 1e-8f);
        tilingData->weightDecay = attrs->GetAttrValue<float>("weight_decay", 0.01f);
    } else {
        tilingData->lr = 0.001f;
        tilingData->beta1 = 0.9f;
        tilingData->beta2 = 0.999f;
        tilingData->epsilon = 1e-8f;
        tilingData->weightDecay = 0.01f;
    }

    tilingContext->SetBlockDim(usedCoreNum);
    tilingContext->SetTilingKey(static_cast<uint64_t>(tilingData->tilingKey));

    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = WORK_SPACE_SIZE;
    }

    OP_LOGD(tilingContext, "MyApplyAdamW tiling: totalNum=%ld, blockFactor=%ld, ubFactor=%ld, coreNum=%ld, tilingKey=%ld",
            totalNum, blockFactor, ubFactor, usedCoreNum, tilingData->tilingKey);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyApplyAdamW)
    .Tiling(MyApplyAdamWTilingArch32)
    .TilingParse<MyApplyAdamWCompileInfoArch32>(TilingPrepare4MyApplyAdamWArch32);

} // namespace optiling