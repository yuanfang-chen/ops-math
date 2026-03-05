/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See
 * LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "my_rms_norm_tiling_arch32.h"
#include "norm/my_rms_norm/op_kernel/my_rms_norm_struct.h"

using namespace ge;

namespace optiling {

using MyRmsNormTilingData = MyRmsNormNs::MyRmsNormTilingData;
using MyRmsNormNs::g_tilingDeclareParams;

constexpr uint64_t WORK_SPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t TILE_SIZE = 32 * 1024;

ge::graphStatus TilingParse4MyRmsNorm(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<MyRmsNormCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);

    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0 || compileInfo->ubSize <= 0),
        OP_LOGE(
            context, "MyRmsNorm GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%ld.", compileInfo->totalCoreNum,
            compileInfo->ubSize),
        return ge::GRAPH_FAILED);

    OP_LOGD(context, "Get totalCoreNum:%d, ubSize:%ld", compileInfo->totalCoreNum, compileInfo->ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4MyRmsNorm(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("MyRmsNormTiling", "tiling context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context, "Entering Tiling4MyRmsNorm");

    auto compileInfo = reinterpret_cast<const MyRmsNormCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto xDesc = context->GetInputDesc(0);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE(context, "x input desc is nullptr"), return ge::GRAPH_FAILED);
    ge::DataType dtypeX = xDesc->GetDataType();

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE(context, "x input shape is nullptr"), return ge::GRAPH_FAILED);

    const gert::StorageShape* weightShape = context->GetInputShape(1);
    OP_CHECK_IF(weightShape == nullptr, OP_LOGE(context, "weight input shape is nullptr"), return ge::GRAPH_FAILED);

    int64_t totalLength = xShape->GetStorageShape().GetShapeSize();
    int64_t hiddenSize = weightShape->GetStorageShape().GetDim(0);
    int64_t batchSize = totalLength / hiddenSize;

    uint32_t schMode = 0;
    int64_t tileSize = hiddenSize;
    int64_t tileNum = 1;

    int64_t elementSize = (dtypeX == ge::DT_FLOAT) ? 4 : 2;
    int64_t requiredUB = hiddenSize * elementSize * 3 + hiddenSize * 4 * 2;

    // BF16 uses same element size as FP16
    if (dtypeX == ge::DT_BF16) {
        elementSize = 2;
        requiredUB = hiddenSize * elementSize * 3 + hiddenSize * 4 * 2;
    }

    if (requiredUB > compileInfo->ubSize / 2) {
        schMode = 1;
        tileSize = TILE_SIZE;
        tileNum = (hiddenSize + tileSize - 1) / tileSize;
    }

    uint32_t usedCoreNum = std::min((int64_t)compileInfo->totalCoreNum, batchSize);
    uint32_t rowsPerCore = batchSize / usedCoreNum;
    uint32_t rowsTailCore = batchSize - rowsPerCore * usedCoreNum;

    auto tilingData = context->GetTilingData<MyRmsNormTilingData>();
    tilingData->totalLength = totalLength;
    tilingData->batchSize = batchSize;
    tilingData->hiddenSize = hiddenSize;
    tilingData->tileSize = tileSize;
    tilingData->tileNum = tileNum;
    tilingData->epsilon = 1e-6f;
    tilingData->invHiddenSize = 1.0f / hiddenSize;
    tilingData->usedCoreNum = usedCoreNum;
    tilingData->rowsPerCore = rowsPerCore;
    tilingData->rowsTailCore = rowsTailCore;
    tilingData->schMode = schMode;

    uint32_t dtypeKey = 0;
    if (dtypeX == ge::DT_FLOAT16) {
        dtypeKey = MY_RMS_NORM_TPL_FP16;
    } else if (dtypeX == ge::DT_FLOAT) {
        dtypeKey = MY_RMS_NORM_TPL_FP32;
    } else if (dtypeX == ge::DT_BF16) {
        dtypeKey = MY_RMS_NORM_TPL_BF16;
    }

    uint32_t schModeUInt = static_cast<uint32_t>(schMode);
    const uint64_t tilingKey = GET_TPL_TILING_KEY(dtypeKey, dtypeKey, dtypeKey, schModeUInt);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(usedCoreNum);

    size_t* workspaces = context->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = WORK_SPACE_SIZE;
    }

    OP_LOGI(
        context, "MyRmsNorm tiling done: batchSize=%ld, hiddenSize=%ld, usedCoreNum=%u, tilingKey=%lu", batchSize,
        hiddenSize, usedCoreNum, tilingKey);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyRmsNorm).Tiling(Tiling4MyRmsNorm).TilingParse<MyRmsNormCompileInfo>(TilingParse4MyRmsNorm);

} // namespace optiling
