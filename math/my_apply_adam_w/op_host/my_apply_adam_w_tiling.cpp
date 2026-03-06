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
 * \file my_apply_adam_w_tiling.cpp
 * \brief Simplified tiling for my_apply_adam_w operator
 */
#include "my_apply_adam_w_tiling.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"

namespace optiling {

static const uint32_t INDEX_VAR = 0;
static const uint32_t INDEX_M = 1;
static const uint32_t INDEX_V = 2;
static const uint32_t INDEX_GRAD = 3;

// TilingData setter
inline static ge::graphStatus SetTilingData(gert::TilingContext* context, MyApplyAdamWTilingData& tilingData)
{
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

// Check input dtype
static ge::graphStatus CheckInputDtype(const gert::TilingContext* context)
{
    auto varTensor = context->GetInputTensor(INDEX_VAR);
    OP_CHECK_NULL_WITH_CONTEXT(context, varTensor);
    auto dtype = context->GetInputDesc(INDEX_VAR)->GetDataType();

    // Only FP32 is supported
    OP_CHECK_IF(
        dtype != ge::DT_FLOAT,
        OP_LOGE(context, "input var dtype only support fp32 currently, please check."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// Check input shape (var, m, v, grad must have same shape)
static ge::graphStatus CheckInputShape(const gert::TilingContext* context)
{
    auto varShape = context->GetInputTensor(INDEX_VAR)->GetStorageShape();
    auto mShape = context->GetInputTensor(INDEX_M)->GetStorageShape();
    auto vShape = context->GetInputTensor(INDEX_V)->GetStorageShape();
    auto gradShape = context->GetInputTensor(INDEX_GRAD)->GetStorageShape();

    bool isSameShape = (varShape.GetShapeSize() == mShape.GetShapeSize()) &&
                       (varShape.GetShapeSize() == vShape.GetShapeSize()) &&
                       (varShape.GetShapeSize() == gradShape.GetShapeSize());

    OP_CHECK_IF(
        !isSameShape,
        OP_LOGE(context, "var, m, v and grad should have same shape, please check."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

// Compute tiling data
static void ComputeTilingData(MyApplyAdamWTilingData& tilingData, const gert::TilingContext* context)
{
    auto varShape = context->GetInputTensor(INDEX_VAR)->GetStorageShape();
    int64_t totalDataNum = static_cast<int64_t>(varShape.GetShapeSize());

    // Get compile info
    auto compileInfo = reinterpret_cast<const MyApplyAdamWCompileInfo*>(context->GetCompileInfo());
    int64_t coreNum = compileInfo->totalCoreNum;
    int64_t ubSize = compileInfo->ubSize;

    // Determine block size based on dtype (only FP32 supported: 4 bytes)
    int64_t dtypeSize = 4;  // FP32: 4 bytes
    int64_t blockSize = 32 / dtypeSize;  // 32 bytes per block

    // Calculate tiling parameters
    int64_t bufSize = ubSize / (dtypeSize * 4);  // 4 tensors: var, m, v, grad
    int64_t numPerCore = (totalDataNum + coreNum - 1) / coreNum;
    numPerCore = (numPerCore + blockSize - 1) / blockSize * blockSize;  // align to block

    int64_t realCoreNum = (totalDataNum + numPerCore - 1) / numPerCore;
    realCoreNum = (realCoreNum > coreNum) ? coreNum : realCoreNum;

    int64_t mainCoreLoop = numPerCore / bufSize;
    int64_t mainCoreTail = numPerCore % bufSize;

    tilingData.set_totalLength(totalDataNum);
    tilingData.set_tileNum(realCoreNum);
    tilingData.set_tileLength(numPerCore);
    tilingData.set_numPerCore(numPerCore);
    tilingData.set_realCoreNum(realCoreNum);
    tilingData.set_mainCoreLoopNum(mainCoreLoop);
    tilingData.set_mainCoreTailLength(mainCoreTail);
    tilingData.set_dataLength(bufSize);
    tilingData.set_blockSize(blockSize);
    tilingData.set_bufSize(bufSize);
}

// Tiling prepare
static ge::graphStatus TilingPrepare(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepare for my_apply_adam_w enter.");

    auto compileInfo = context->GetCompiledInfo<MyApplyAdamWCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();

    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0),
        OP_LOGE(context, "fail to get core num."), return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);

    OP_CHECK_IF(
        (compileInfo->ubSize <= 0),
        OP_LOGE(context, "fail to get ub size."), return ge::GRAPH_FAILED);

    OP_LOGD(context, "TilingPrepare for my_apply_adam_w exit.");
    return ge::GRAPH_SUCCESS;
}

// Main tiling function
static ge::graphStatus Tiling4MyApplyAdamW(gert::TilingContext* context)
{
    OP_LOGD(context, "Tiling4MyApplyAdamW enter.");

    // Check dtype
    OP_CHECK_IF(
        CheckInputDtype(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "input dtype check failed."), return ge::GRAPH_FAILED);

    // Check shape
    OP_CHECK_IF(
        CheckInputShape(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "input shape check failed."), return ge::GRAPH_FAILED);

    // Create tiling data
    MyApplyAdamWTilingData tilingData;
    ComputeTilingData(tilingData, context);

    // Set tiling data to context
    OP_CHECK_IF(
        SetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "set tiling data fail."), return ge::GRAPH_FAILED);

    // Set block dim
    context->SetBlockDim(tilingData.get_realCoreNum());

    OP_LOGI(
        context,
        "tilingData: totalLength=%ld, tileNum=%ld, tileLength=%ld, numPerCore=%ld, realCoreNum=%ld, "
        "mainCoreLoopNum=%ld, mainCoreTailLength=%ld, dataLength=%ld, blockSize=%ld, bufSize=%ld",
        tilingData.get_totalLength(), tilingData.get_tileNum(), tilingData.get_tileLength(),
        tilingData.get_numPerCore(), tilingData.get_realCoreNum(), tilingData.get_mainCoreLoopNum(),
        tilingData.get_mainCoreTailLength(), tilingData.get_dataLength(), tilingData.get_blockSize(),
        tilingData.get_bufSize());

    OP_LOGD(context, "Tiling4MyApplyAdamW exit.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyApplyAdamW)
    .Tiling(Tiling4MyApplyAdamW)
    .TilingParse<MyApplyAdamWCompileInfo>(TilingPrepare);

} // namespace optiling
