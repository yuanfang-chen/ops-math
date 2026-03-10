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
    OP_LOGD(context->GetNodeName(), "[DEBUG] Entering GetPlatformInfo");
    
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetPlatformInfo: platformInfo is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetPlatformInfo: platformInfo ptr=%p", (void*)platformInfo);
    
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetPlatformInfo: coreNum=%ld", coreNum);
    if (coreNum <= 0) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetPlatformInfo: coreNum = %ld is invalid", coreNum);
        return ge::GRAPH_FAILED;
    }
    
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetPlatformInfo: ubSize=%lu", ubSize);
    if (ubSize == 0) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetPlatformInfo: ubSize is 0");
        return ge::GRAPH_FAILED;
    }
    
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetPlatformInfo: SUCCESS - coreNum=%ld, ubSize=%lu", coreNum, ubSize);
    return ge::GRAPH_SUCCESS;
}

// Get input shape and data type
static ge::graphStatus GetInputInfo(
    gert::TilingContext* context,
    int64_t& totalNum,
    ge::DataType& dataType)
{
    OP_LOGD(context->GetNodeName(), "[DEBUG] Entering GetInputInfo");
    
    // Get var shape (input 0)
    auto varShape = context->GetInputShape(0);
    if (varShape == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetInputInfo: var shape is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: varShape ptr=%p", (void*)varShape);
    
    auto storageShape = varShape->GetStorageShape();
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: storageShape dims=%d", storageShape.GetDimNum());
    
    // Validate dimension range (1-8D)
    int64_t dimNum = storageShape.GetDimNum();
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: dimNum=%ld", dimNum);
    if (dimNum < 1 || dimNum > 8) {
        OP_LOGE(context->GetNodeName(), "shape dim = %ld, should be in [1, 8]", dimNum);
        return ge::GRAPH_FAILED;
    }
    
    // Calculate total elements
    totalNum = storageShape.GetShapeSize();
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: totalNum=%ld", totalNum);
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
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: varDesc ptr=%p", (void*)varDesc);
    
    dataType = varDesc->GetDataType();
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: dataType=%d", (int)dataType);
    
    // Validate data type (Phase 1: only float32)
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT};
    if (supportedDtype.find(dataType) == supportedDtype.end()) {
        OP_LOGE(context->GetNodeName(), "unsupported dtype: %d, Phase 1 only supports float32", dataType);
        return ge::GRAPH_FAILED;
    }
    
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetInputInfo: SUCCESS - totalNum=%ld, dtype=%d", totalNum, (int)dataType);
    return ge::GRAPH_SUCCESS;
}

// Calculate Tiling parameters
static ge::graphStatus CalcTilingParams(
    int64_t totalNum,
    uint64_t ubSize,
    int64_t coreNum,
    MyApplyAdamWV2TilingParam& tilingParam)
{
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] Entering CalcTilingParams: totalNum=%ld, ubSize=%lu, coreNum=%ld", 
            totalNum, ubSize, coreNum);
    
    tilingParam.totalNum = totalNum;
    
    // Phase 1: Only float32 supported
    int64_t dtypeSize = 4;  // sizeof(float)
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: dtypeSize=%ld", dtypeSize);
    
    // Multi-core tiling: distribute data across cores
    tilingParam.blockFactor = CeilDiv(totalNum, coreNum);
    tilingParam.usedCoreNum = CeilDiv(totalNum, tilingParam.blockFactor);
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: blockFactor=%ld, usedCoreNum=%ld", 
            tilingParam.blockFactor, tilingParam.usedCoreNum);
    
    // UB tiling: calculate elements per iteration
    // Buffer count: 4 input + 3 output + 6 temp = 13 buffers
    // Reserve 10% for alignment and metadata
    int64_t bufferCount = 13;
    int64_t ubAvailable = static_cast<int64_t>(ubSize * 0.9);
    int64_t ubBlockSize = ubAvailable / (bufferCount * dtypeSize);
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: bufferCount=%ld, ubAvailable=%ld, ubBlockSize=%ld",
            bufferCount, ubAvailable, ubBlockSize);
    
    // Align to 32 bytes (8 floats for float32)
    int64_t alignSize = 32 / dtypeSize;
    tilingParam.ubFactor = FloorAlign(ubBlockSize, alignSize);
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: alignSize=%ld, ubFactor=%ld",
            alignSize, tilingParam.ubFactor);
    
    // Ensure ubFactor is reasonable (at least 256 elements)
    tilingParam.ubFactor = std::max(tilingParam.ubFactor, static_cast<int64_t>(256));
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: ubFactor after max=%ld", tilingParam.ubFactor);
    
    // Cap ubFactor to blockFactor
    tilingParam.ubFactor = std::min(tilingParam.ubFactor, tilingParam.blockFactor);
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: final ubFactor=%ld", tilingParam.ubFactor);
    
    // Set TilingKey based on data type (Phase 1: only float32)
    tilingParam.tilingKey = TILING_KEY_FP32;
    OP_LOGD("MyApplyAdamWV2", "[DEBUG] CalcTilingParams: tilingKey=%d", tilingParam.tilingKey);
    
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
    OP_LOGD(context->GetNodeName(), "[DEBUG] Entering GetScalarParams");
    
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: GetAttrs failed");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: attrs ptr=%p", (void*)attrs);
    
    // Get lr (learning rate)
    const float* lrPtr = attrs->GetAttrPointer<float>(LR_ATTR_INDEX);
    if (lrPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: lr attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.lr = *lrPtr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: lr=%f", tilingParam.lr);
    if (tilingParam.lr < 0.0f) {
        OP_LOGE(context->GetNodeName(), "lr = %f is invalid, should be >= 0", tilingParam.lr);
        return ge::GRAPH_FAILED;
    }
    
    // Get beta1
    const float* beta1Ptr = attrs->GetAttrPointer<float>(BETA1_ATTR_INDEX);
    if (beta1Ptr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: beta1 attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.beta1 = *beta1Ptr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: beta1=%f", tilingParam.beta1);
    if (tilingParam.beta1 < 0.0f || tilingParam.beta1 >= 1.0f) {
        OP_LOGE(context->GetNodeName(), "beta1 = %f is invalid, should be in [0, 1)", tilingParam.beta1);
        return ge::GRAPH_FAILED;
    }
    
    // Get beta2
    const float* beta2Ptr = attrs->GetAttrPointer<float>(BETA2_ATTR_INDEX);
    if (beta2Ptr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: beta2 attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.beta2 = *beta2Ptr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: beta2=%f", tilingParam.beta2);
    if (tilingParam.beta2 < 0.0f || tilingParam.beta2 >= 1.0f) {
        OP_LOGE(context->GetNodeName(), "beta2 = %f is invalid, should be in [0, 1)", tilingParam.beta2);
        return ge::GRAPH_FAILED;
    }
    
    // Get weight_decay
    const float* weightDecayPtr = attrs->GetAttrPointer<float>(WEIGHT_DECAY_ATTR_INDEX);
    if (weightDecayPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: weight_decay attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.weightDecay = *weightDecayPtr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: weight_decay=%f", tilingParam.weightDecay);
    if (tilingParam.weightDecay < 0.0f) {
        OP_LOGE(context->GetNodeName(), "weight_decay = %f is invalid, should be >= 0", tilingParam.weightDecay);
        return ge::GRAPH_FAILED;
    }
    
    // Get epsilon
    const float* epsilonPtr = attrs->GetAttrPointer<float>(EPSILON_ATTR_INDEX);
    if (epsilonPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: epsilon attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.epsilon = *epsilonPtr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: epsilon=%f", tilingParam.epsilon);
    if (tilingParam.epsilon <= 0.0f) {
        OP_LOGE(context->GetNodeName(), "epsilon = %f is invalid, should be > 0", tilingParam.epsilon);
        return ge::GRAPH_FAILED;
    }
    
    // Get amsgrad
    const bool* amsgradPtr = attrs->GetAttrPointer<bool>(AMSGRAD_ATTR_INDEX);
    if (amsgradPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: amsgrad attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.amsgrad = *amsgradPtr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: amsgrad=%d", tilingParam.amsgrad);
    
    // Get maximize
    const bool* maximizePtr = attrs->GetAttrPointer<bool>(MAXIMIZE_ATTR_INDEX);
    if (maximizePtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] GetScalarParams: maximize attr is nullptr");
        return ge::GRAPH_FAILED;
    }
    tilingParam.maximize = *maximizePtr;
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: maximize=%d", tilingParam.maximize);
    
    OP_LOGD(context->GetNodeName(), "[DEBUG] GetScalarParams: SUCCESS");
    return ge::GRAPH_SUCCESS;
}

// Main Tiling function
static ge::graphStatus MyApplyAdamWV2TilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "[DEBUG] ============================================");
    OP_LOGD(context->GetNodeName(), "[DEBUG] Entering MyApplyAdamWV2TilingFunc");
    OP_LOGD(context->GetNodeName(), "[DEBUG] ============================================");
    
    // Step 1: Get platform information
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 1: GetPlatformInfo");
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    auto status = GetPlatformInfo(context, ubSize, coreNum);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: GetPlatformInfo failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 2: Get input shape and data type
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 2: GetInputInfo");
    int64_t totalNum = 0;
    ge::DataType dataType = ge::DT_UNDEFINED;
    status = GetInputInfo(context, totalNum, dataType);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: GetInputInfo failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 3: Calculate Tiling parameters
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 3: CalcTilingParams");
    MyApplyAdamWV2TilingParam tilingParam;
    status = CalcTilingParams(totalNum, ubSize, coreNum, tilingParam);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: CalcTilingParams failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 4: Get scalar parameters
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 4: GetScalarParams");
    status = GetScalarParams(context, tilingParam);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: GetScalarParams failed");
        return ge::GRAPH_FAILED;
    }
    
    // Step 5: Set TilingData
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 5: Set TilingData");
    auto tilingData = context->GetTilingData<MyApplyAdamWV2TilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: tilingData is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: tilingData ptr=%p", (void*)tilingData);
    
    // Multi-core parameters
    tilingData->set_totalNum(tilingParam.totalNum);
    tilingData->set_usedCoreNum(tilingParam.usedCoreNum);
    tilingData->set_blockFactor(tilingParam.blockFactor);
    tilingData->set_ubFactor(tilingParam.ubFactor);
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: set totalNum=%ld, usedCoreNum=%ld, blockFactor=%ld, ubFactor=%ld",
            tilingParam.totalNum, tilingParam.usedCoreNum, tilingParam.blockFactor, tilingParam.ubFactor);
    
    // Scalar parameters
    tilingData->set_lr(tilingParam.lr);
    tilingData->set_beta1(tilingParam.beta1);
    tilingData->set_beta2(tilingParam.beta2);
    tilingData->set_epsilon(tilingParam.epsilon);
    tilingData->set_weightDecay(tilingParam.weightDecay);
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: set lr=%f, beta1=%f, beta2=%f, epsilon=%f, weightDecay=%f",
            tilingParam.lr, tilingParam.beta1, tilingParam.beta2, tilingParam.epsilon, tilingParam.weightDecay);
    
    // Boolean flags (as int64_t)
    tilingData->set_amsgrad(tilingParam.amsgrad ? 1 : 0);
    tilingData->set_maximize(tilingParam.maximize ? 1 : 0);
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: set amsgrad=%d, maximize=%d",
            tilingParam.amsgrad, tilingParam.maximize);
    
    // TilingKey
    tilingData->set_tilingKey(tilingParam.tilingKey);
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: set tilingKey=%d", tilingParam.tilingKey);
    
    // Step 6: Set BlockDim and TilingKey
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 6: SetBlockDim and SetTilingKey");
    context->SetBlockDim(tilingParam.usedCoreNum);
    context->SetTilingKey(tilingParam.tilingKey);
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: SetBlockDim(%ld), SetTilingKey(%d)",
            tilingParam.usedCoreNum, tilingParam.tilingKey);
    
    // Step 7: Set Workspace (Phase 1: no workspace needed)
    OP_LOGD(context->GetNodeName(), "[DEBUG] Step 7: Set Workspace");
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: currentWorkspace is null");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 16 * 1024 *1024;
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: workspaceSize=0");
    
    // Log Tiling parameters (for debugging)
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2 Tiling SUCCESS: totalNum=%ld, usedCoreNum=%ld, blockFactor=%ld, ubFactor=%ld",
            tilingParam.totalNum, tilingParam.usedCoreNum, tilingParam.blockFactor, tilingParam.ubFactor);
    OP_LOGD(context->GetNodeName(), "[DEBUG] ============================================");
    OP_LOGD(context->GetNodeName(), "[DEBUG] MyApplyAdamWV2TilingFunc: COMPLETED SUCCESSFULLY");
    OP_LOGD(context->GetNodeName(), "[DEBUG] ============================================");
    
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

// GenSimplifiedKey function - generates simplified key for caching
// This is required for IMPL_OP_OPTILING to properly register [GenSimplifiedKey]
ge::graphStatus GenSimplifiedKeyForMyApplyAdamWV2(gert::TilingContext* context, ge::char_t* simplifiedKey)
{
    constexpr size_t DEST_MAX = 100;
    constexpr size_t MAX_LEN_SIMPLIFIED_KEY = 256;
    
    if (simplifiedKey == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "GenSimplifiedKeyForMyApplyAdamWV2 SimplifiedKey is null");
        return ge::GRAPH_FAILED;
    }
    
    if (context == nullptr) {
        OP_LOGE("MyApplyAdamWV2", "GenSimplifiedKeyForMyApplyAdamWV2 Context is null");
        return ge::GRAPH_FAILED;
    }
    
    // Generate simplified key based on operator characteristics
    // For my_apply_adam_w_v2, use a simple fixed key since it's a basic element-wise op
    std::string simpleKeyTemp = "my_apply_adam_w_v2_v1";
    
    errno_t err = strcat_s(simplifiedKey, DEST_MAX, simpleKeyTemp.c_str());
    if (err != 0) {
        OP_LOGE("MyApplyAdamWV2", "GenSimplifiedKey strcat_s failed with error code %d", err);
        return ge::GRAPH_FAILED;
    }
    
    if (strlen(simplifiedKey) > MAX_LEN_SIMPLIFIED_KEY) {
        OP_LOGE("MyApplyAdamWV2", "len of simplifiedKey exceeds max length");
        return ge::GRAPH_FAILED;
    }
    
    OP_LOGD("MyApplyAdamWV2", "GenSimplifiedKeyForMyApplyAdamWV2: %s", simplifiedKey);
    return ge::GRAPH_SUCCESS;
}

// Register Tiling function with TilingParse
IMPL_OP_OPTILING(MyApplyAdamWV2)
    .Tiling(MyApplyAdamWV2TilingFunc)
    .TilingParse<MyApplyAdamWV2CompileInfo>(TilingPrepareForMyApplyAdamWV2);

}  // namespace optiling
