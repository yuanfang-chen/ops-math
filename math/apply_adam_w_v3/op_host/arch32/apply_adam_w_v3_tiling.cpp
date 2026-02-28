/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. 
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "apply_adam_w_v3_tiling.h"

using namespace ge;

namespace optiling {
const size_t SYS_WORKSPACE = 16777216;
constexpr static int32_t OPTIONAL_INPUT_INDEX = 11;
const static std::map<size_t, string> TENSOR_INDEX_LIST = {{1, "m"}, {2, "v"}, {10, "grad"}};
const static std::map<size_t, string> SCALAR_INDEX_LIST = {{3, "beta1_power"},  {4, "beta2_power"}, {5, "lr"},
                                                            {6, "weight_decay"}, {7, "beta1"},       {8, "beta2"},
                                                            {9, "epsilon"}};

constexpr uint32_t FP16_TILING_KEY = 1;
constexpr uint32_t BF16_TILING_KEY = 2;
constexpr uint32_t FP32_TILING_KEY = 3;
constexpr uint32_t AMSGRAD_FP16_TILING_KEY = 11;
constexpr uint32_t AMSGRAD_BF16_TILING_KEY = 12;
constexpr uint32_t AMSGRAD_FP32_TILING_KEY = 13;

static int64_t FloatToInt64Bits(float value) {
    int64_t result;
    memcpy(&result, &value, sizeof(float));
    return result;
}

static float GetScalarValueFloat(gert::TilingContext* context, size_t inputIdx) {
    auto inputTensor = context->GetInputTensor(inputIdx);
    if (inputTensor == nullptr) {
        return 0.0f;
    }
    auto inputDesc = context->GetInputDesc(inputIdx);
    if (inputDesc == nullptr) {
        return 0.0f;
    }
    ge::DataType dtype = inputDesc->GetDataType();
    const float* dataFloat = inputTensor->GetData<float>();
    const uint16_t* dataHalf = inputTensor->GetData<uint16_t>();
    if (dtype == ge::DT_FLOAT) {
        if (dataFloat == nullptr) return 0.0f;
        return *dataFloat;
    } else if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        if (dataHalf == nullptr) return 0.0f;
        return static_cast<float>(*dataHalf);
    }
    return 0.0f;
}

ge::graphStatus ApplyAdamWV3Tiling::CheckIsScalar(size_t inputIdx) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus ApplyAdamWV3Tiling::CheckSameShape(size_t inputIdx, const gert::Shape& input0Shape) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV3Tiling::CheckSameDtype(size_t inputIdx, const ge::DataType& input0Dtype) {
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV3Tiling::CheckShapeAndType() {
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    ge::DataType input0Dtype = inputDesc->GetDataType();

    for (size_t idx = 1; idx < OPTIONAL_INPUT_INDEX; idx++) {
        if (idx == 3 || idx == 4 || idx == 5 || idx == 6 || idx == 7 || idx == 8 || idx == 9) {
            OP_CHECK_IF(CheckIsScalar(idx) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_, "input %zu is not scalar.", idx),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(CheckSameShape(idx, inputStorageShape) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_, "input %zu shape is not same as input0.", idx),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(CheckSameDtype(idx, input0Dtype) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_, "input %zu dtype is not same as input0.", idx),
                        return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV3Tiling::ReadScalarInputs() {
    beta1Power_ = GetScalarValueFloat(tilingContext_, 3);
    beta2Power_ = GetScalarValueFloat(tilingContext_, 4);
    lr_ = GetScalarValueFloat(tilingContext_, 5);
    weightDecay_ = GetScalarValueFloat(tilingContext_, 6);
    beta1_ = GetScalarValueFloat(tilingContext_, 7);
    beta2_ = GetScalarValueFloat(tilingContext_, 8);
    epsilon_ = GetScalarValueFloat(tilingContext_, 9);

    OP_LOGD(tilingContext_, "Scalar inputs: beta1Power=%f, beta2Power=%f, lr=%f, weightDecay=%f, beta1=%f, beta2=%f, epsilon=%f",
            beta1Power_, beta2Power_, lr_, weightDecay_, beta1_, beta2_, epsilon_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV3Tiling::CalcTilingParams() {
    auto compileInfo = reinterpret_cast<const ApplyAdamWV3CompileInfo*>(tilingContext_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);

    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    totalLength_ = storageShape.GetShapeSize();

    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    ge::DataType inputDtype = inputDesc->GetDataType();

    OP_LOGD(tilingContext_, "totalLength=%ld, coreNum=%lu, ubSize=%lu, dtype=%d", 
            totalLength_, compileInfo->coreNum, compileInfo->ubSize, inputDtype);

    uint64_t ubSize = compileInfo->ubSize;
    constexpr uint64_t ubSizeAlign = 256;
    constexpr uint64_t elementSize = 4;
    uint64_t maxTileLength = (ubSize / 2 / elementSize / ubSizeAlign) * ubSizeAlign;
    if (maxTileLength == 0) {
        maxTileLength = ubSizeAlign;
    }

    uint32_t baseKey = FP32_TILING_KEY;
    if (inputDtype == ge::DT_FLOAT16) {
        baseKey = FP16_TILING_KEY;
    } else if (inputDtype == ge::DT_BF16) {
        baseKey = BF16_TILING_KEY;
    } else {
        baseKey = FP32_TILING_KEY;
    }

    uint32_t tilingKey = amsgradAttr_ ? (baseKey + 10) : baseKey;

    tilingData_.set_tilingKey(tilingKey);
    tilingData_.set_usedCoreNum(1);
    tilingData_.set_totalLength(totalLength_);
    tilingData_.set_loopNumPerCore(1);
    tilingData_.set_tileLength(totalLength_);
    tilingData_.set_alignNum(ubSizeAlign);
    tilingData_.set_beta1Power(FloatToInt64Bits(beta1Power_));
    tilingData_.set_beta2Power(FloatToInt64Bits(beta2Power_));
    tilingData_.set_lr(FloatToInt64Bits(lr_));
    tilingData_.set_weightDecay(FloatToInt64Bits(weightDecay_));
    tilingData_.set_beta1(FloatToInt64Bits(beta1_));
    tilingData_.set_beta2(FloatToInt64Bits(beta2_));
    tilingData_.set_epsilon(FloatToInt64Bits(epsilon_));
    tilingData_.set_maximizeFactor(FloatToInt64Bits(maximizeAttr_ ? -1.0f : 1.0f));

    tilingContext_->SetBlockDim(1);
    tilingContext_->SetTilingKey(tilingKey);

    size_t* workspaces = tilingContext_->GetWorkspaceSizes(1);
    if (workspaces != nullptr) {
        workspaces[0] = SYS_WORKSPACE;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV3Tiling::SetTilingData() {
    tilingData_.SaveToBuffer(tilingContext_->GetRawTilingData()->GetData(), 
                             tilingContext_->GetRawTilingData()->GetCapacity());
    tilingContext_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV3Tiling::RunTiling() {
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext_, "Check shape and type failed"),
                return ge::GRAPH_FAILED);

    auto attrs = tilingContext_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, attrs);

    const bool* amsgradAttr = attrs->GetAttrPointer<bool>(0);
    amsgradAttr_ = amsgradAttr != nullptr ? *amsgradAttr : false;

    const bool* maximizeAttr = attrs->GetAttrPointer<bool>(1);
    maximizeAttr_ = maximizeAttr != nullptr ? *maximizeAttr : false;
    
    OP_CHECK_IF(ReadScalarInputs() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_, "Read scalar inputs failed"),
                    return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(CalcTilingParams() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_, "Calc tiling params failed"),
                    return ge::GRAPH_FAILED);
    
    return SetTilingData();
}

static ge::graphStatus TilingForApplyAdamWV3(gert::TilingContext* context) {
    if (context == nullptr) {
        OP_LOGE("ApplyAdamWV3Tiling", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD("ApplyAdamWV3Tiling", "Enter TilingForApplyAdamWV3");

    ApplyAdamWV3Tiling tiling(context);
    return tiling.RunTiling();
}

static ge::graphStatus TilingPrepareForApplyAdamWV3(gert::TilingParseContext* context) {
    OP_LOGD(context, "TilingPrepareForApplyAdamWV3 enter.");
    
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdamWV3CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    
    compileInfoPtr->coreNum = 1;
    compileInfoPtr->ubSize = 1024 * 1024;
    
    auto platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr != nullptr) {
        try {
            auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
            uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
            if (coreNum > 0) {
                compileInfoPtr->coreNum = coreNum;
            }
            uint64_t ubSizeTemp = 0;
            ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeTemp);
            if (ubSizeTemp > 0) {
                compileInfoPtr->ubSize = ubSizeTemp;
            }
        } catch (...) {
            OP_LOGW(context, "Failed to get platform info, using default values");
        }
    } else {
        OP_LOGW(context, "Platform info is null, using default values");
    }
    
    OP_LOGD(context, "TilingPrepareForApplyAdamWV3 exit. coreNum=%lu, ubSize=%lu", 
            compileInfoPtr->coreNum, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdamWV3).Tiling(TilingForApplyAdamWV3).TilingParse<ApplyAdamWV3CompileInfo>(TilingPrepareForApplyAdamWV3);
}  // namespace optiling
