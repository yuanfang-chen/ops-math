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
 * \brief Tiling strategy implementation for my_apply_adam_w_v2 operator (Host side)
 */

#include "my_apply_adam_w_v2_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

namespace optiling {

// Utility functions
static int64_t CeilDiv(int64_t a, int64_t b) {
    if (b <= 0) return 0;
    return (a + b - 1) / b;
}

static int64_t FloorAlign(int64_t a, int64_t b) {
    if (b <= 0) return 0;
    return (a / b) * b;
}

// Get platform information
static ge::graphStatus GetPlatformInfo(
    gert::TilingContext* context,
    uint64_t& ubSize,
    int64_t& coreNum)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "platformInfo is null");
        return ge::GRAPH_FAILED;
    }
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum <= 0) {
        OP_LOGE(context->GetNodeName(), "coreNum = %ld is invalid", coreNum);
        return ge::GRAPH_FAILED;
    }
    
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        OP_LOGE(context->GetNodeName(), "ubSize is 0");
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

// Get input shape and data type
static ge::graphStatus GetInputInfo(
    gert::TilingContext* context,
    int64_t& totalNum,
    ge::DataType& dataType)
{
    // Get var shape (input 0)
    auto varShape = context->GetInputShape(0);
    if (varShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "var shape is null");
        return ge::GRAPH_FAILED;
    }
    
    auto storageShape = varShape->GetStorageShape();
    
    // Validate dimension range (1-8D)
    int64_t dimNum = storageShape.GetDimNum();
    if (dimNum < 1 || dimNum > 8) {
        OP_LOGE(context->GetNodeName(), "shape dim = %ld, should be in [1, 8]", dimNum);
        return ge::GRAPH_FAILED;
    }
    
    // Calculate total elements
    totalNum = storageShape.GetShapeSize();
    if (totalNum <= 0) {
        OP_LOGE(context->GetNodeName(), "totalNum = %ld is invalid", totalNum);
        return ge::GRAPH_FAILED;
    }
    
    // Get data type
    auto varDesc = context->GetInputDesc(0);
    if (varDesc == nullptr) {
        OP_LOGE(context->GetNodeName(), "var desc is null");
        return ge::GRAPH_FAILED;
    }
    
    dataType = varDesc->GetDataType();
    
    // Validate data type (Phase 1: only float32)
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT};
    if (supportedDtype.find(dataType) == supportedDtype.end()) {
        OP_LOGE(context->GetNodeName(), "unsupported dtype: %d, Phase 1 only supports float32", dataType);
        return ge::GRAPH_FAILED;
    }
    
    return ge::GRAPH_SUCCESS;
}

// Calculate Tiling parameters
static ge::graphStatus CalcTilingParams(
    int64_t totalNum,
    uint64_t ubSize,
    int64_t coreNum,
    MyApplyAdamWV2TilingParam& tilingParam)
{
    tilingParam.totalNum = totalNum;
    
    // Phase 1: Only float32 supported
    int64_t dtypeSize = 4;  // sizeof(float)
    
    // Multi-core tiling: distribute data across cores
    tilingParam.blockFactor = CeilDiv(totalNum, coreNum);
    tilingParam.usedCoreNum = CeilDiv(totalNum, tilingParam.blockFactor);
    
    // UB tiling: calculate elements per iteration
    // Buffer count: 4 input + 3 output + 6 temp = 13 buffers
    // Reserve 10% for alignment and metadata
    int64_t bufferCount = 13;
    int64_t ubAvailable = static_cast<int64_t>(ubSize * 0.9);
    int64_t ubBlockSize = ubAvailable / (bufferCount * dtypeSize);
    
    // Align to 32 bytes (8 floats for float32)
    int64_t alignSize = 32 / dtypeSize;
    tilingParam.ubFactor = FloorAlign(ubBlockSize, alignSize);
    
    // Ensure ubFactor is reasonable (at least 256 elements)
    tilingParam.ubFactor = std::max(tilingParam.ubFactor, static_cast<int64_t>(256));
    
    // Cap ubFactor to blockFactor
    tilingParam.ubFactor = std::min(tilingParam.ubFactor, tilingParam.blockFactor);
    
    // Set TilingKey based on data type (Phase 1: only float32)
    tilingParam.tilingKey = TILING_KEY_FP32;
    
    return ge::GRAPH_SUCCESS;
}

// Attribute indices (must match the order in op_def)
constexpr int LR_ATTR_INDEX = 0;
constexpr int BETA1_ATTR_INDEX = 1;
constexpr int BETA2_ATTR_INDEX = 2;
constexpr int WEIGHT_DECAY_ATTR_INDEX = 3;
constexpr int EPSILON_ATTR_INDEX = 4;
constexpr int AMSGRAD_ATTR_INDEX = 5;
constexpr int MAXIMIZE_ATTR_INDEX = 6;

// Get scalar parameters from attributes
static ge::graphStatus GetScalarParams(
    gert::TilingContext* context,
    MyApplyAdamWV2TilingParam& tilingParam)
{
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetAttrs failed");
        return ge::GRAPH_FAILED;
    }
    
    // Get lr (learning rate)
    const float* lrPtr = attrs->GetAttrPointer<float>(LR_ATTR_INDEX);
    if (lrPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "lr attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.lr = *lrPtr;
    if (tilingParam.lr < 0.0f) {
        OP_LOGE(context->GetNodeName(), "lr = %f is invalid, should be >= 0", tilingParam.lr);
        return ge::GRAPH_FAILED;
    }
    
    // Get beta1
    const float* beta1Ptr = attrs->GetAttrPointer<float>(BETA1_ATTR_INDEX);
    if (beta1Ptr == nullptr) {
        OP_LOGE(context->GetNodeName(), "beta1 attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.beta1 = *beta1Ptr;
    if (tilingParam.beta1 < 0.0f || tilingParam.beta1 >= 1.0f) {
        OP_LOGE(context->GetNodeName(), "beta1 = %f is invalid, should be in [0, 1)", tilingParam.beta1);
        return ge::GRAPH_FAILED;
    }
    
    // Get beta2
    const float* beta2Ptr = attrs->GetAttrPointer<float>(BETA2_ATTR_INDEX);
    if (beta2Ptr == nullptr) {
        OP_LOGE(context->GetNodeName(), "beta2 attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.beta2 = *beta2Ptr;
    if (tilingParam.beta2 < 0.0f || tilingParam.beta2 >= 1.0f) {
        OP_LOGE(context->GetNodeName(), "beta2 = %f is invalid, should be in [0, 1)", tilingParam.beta2);
        return ge::GRAPH_FAILED;
    }
    
    // Get weight_decay
    const float* weightDecayPtr = attrs->GetAttrPointer<float>(WEIGHT_DECAY_ATTR_INDEX);
    if (weightDecayPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "weight_decay attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.weightDecay = *weightDecayPtr;
    if (tilingParam.weightDecay < 0.0f) {
        OP_LOGE(context->GetNodeName(), "weight_decay = %f is invalid, should be >= 0", tilingParam.weightDecay);
        return ge::GRAPH_FAILED;
    }
    
    // Get epsilon
    const float* epsilonPtr = attrs->GetAttrPointer<float>(EPSILON_ATTR_INDEX);
    if (epsilonPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "epsilon attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.epsilon = *epsilonPtr;
    if (tilingParam.epsilon <= 0.0f) {
        OP_LOGE(context->GetNodeName(), "epsilon = %f is invalid, should be > 0", tilingParam.epsilon);
        return ge::GRAPH_FAILED;
    }
    
    // Get amsgrad
    const bool* amsgradPtr = attrs->GetAttrPointer<bool>(AMSGRAD_ATTR_INDEX);
    if (amsgradPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "amsgrad attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.amsgrad = *amsgradPtr;
    
    // Get maximize
    const bool* maximizePtr = attrs->GetAttrPointer<bool>(MAXIMIZE_ATTR_INDEX);
    if (maximizePtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "maximize attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.maximize = *maximizePtr;
    
    return ge::GRAPH_SUCCESS;
}

// Main Tiling function
static ge::graphStatus MyApplyAdamWV2TilingFunc(gert::TilingContext* context)
{
    // Step 1: Get platform information
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    auto status = GetPlatformInfo(context, ubSize, coreNum);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "GetPlatformInfo failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 2: Get input shape and data type
    int64_t totalNum = 0;
    ge::DataType dataType = ge::DT_UNDEFINED;
    status = GetInputInfo(context, totalNum, dataType);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "GetInputInfo failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 3: Calculate Tiling parameters
    MyApplyAdamWV2TilingParam tilingParam;
    status = CalcTilingParams(totalNum, ubSize, coreNum, tilingParam);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "CalcTilingParams failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 4: Get scalar parameters
    status = GetScalarParams(context, tilingParam);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "GetScalarParams failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 5: Set TilingData
    auto tilingData = context->GetTilingData<MyApplyAdamWV2TilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context->GetNodeName(), "tilingData is null");
        return ge::GRAPH_FAILED;
    }
    
    // Multi-core parameters
    tilingData->set_totalNum(tilingParam.totalNum);
    tilingData->set_usedCoreNum(tilingParam.usedCoreNum);
    tilingData->set_blockFactor(tilingParam.blockFactor);
    tilingData->set_ubFactor(tilingParam.ubFactor);
    
    // Scalar parameters
    tilingData->set_lr(tilingParam.lr);
    tilingData->set_beta1(tilingParam.beta1);
    tilingData->set_beta2(tilingParam.beta2);
    tilingData->set_epsilon(tilingParam.epsilon);
    tilingData->set_weightDecay(tilingParam.weightDecay);
    
    // Boolean flags (as int64_t)
    tilingData->set_amsgrad(tilingParam.amsgrad ? 1 : 0);
    tilingData->set_maximize(tilingParam.maximize ? 1 : 0);
    
    // TilingKey
    tilingData->set_tilingKey(tilingParam.tilingKey);
    
    // Step 6: Set BlockDim and TilingKey
    context->SetBlockDim(tilingParam.usedCoreNum);
    context->SetTilingKey(tilingParam.tilingKey);
    
    // Step 7: Set Workspace (Phase 1: no workspace needed)
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "currentWorkspace is null");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;
    
    // Log Tiling parameters (for debugging)
    OP_LOGD(context->GetNodeName(), "MyApplyAdamWV2 Tiling: totalNum=%ld, usedCoreNum=%ld, blockFactor=%ld, ubFactor=%ld",
            tilingParam.totalNum, tilingParam.usedCoreNum, tilingParam.blockFactor, tilingParam.ubFactor);
    
    return ge::GRAPH_SUCCESS;
}

// TilingParse function - provides platform info at compile time
// This is required for IMPL_OP_OPTILING to properly initialize compileInfo
ge::graphStatus TilingPrepareForMyApplyAdamWV2(gert::TilingParseContext* context)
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

// Register Tiling function with TilingParse
IMPL_OP_OPTILING(MyApplyAdamWV2)
    .Tiling(MyApplyAdamWV2TilingFunc)
    .TilingParse<MyApplyAdamWV2CompileInfo>(TilingPrepareForMyApplyAdamWV2);

}  // namespace optiling
