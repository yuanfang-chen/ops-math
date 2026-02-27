/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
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
#include "apply_adam_w_v2_tiling.h"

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

ge::graphStatus ApplyAdamWV2Tiling::CheckIsScalar(size_t inputIdx) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto storageShape = inputShape->GetStorageShape();
    if (storageShape.IsScalar() || storageShape.GetShapeSize() == 1) {
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus ApplyAdamWV2Tiling::CheckSameShape(size_t inputIdx, const gert::Shape& input0Shape) {
    auto inputShape = tilingContext_->GetInputShape(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto curStorageShape = inputShape->GetStorageShape();
    if (curStorageShape != input0Shape) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2Tiling::CheckSameDtype(size_t inputIdx, const ge::DataType& input0Dtype) {
    auto inputDesc = tilingContext_->GetInputDesc(inputIdx);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto curDtype = inputDesc->GetDataType();
    if (curDtype != input0Dtype) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2Tiling::CheckShapeAndType() {
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    auto inputStorageShape = inputShape->GetStorageShape();

    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    auto inputDtype = inputDesc->GetDataType();
    
    for (const auto& pair : SCALAR_INDEX_LIST) {
        OP_CHECK_IF(CheckIsScalar(pair.first) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_->GetNodeName(), "Input %s must be scalar.",
                                                        pair.second.c_str()),
                        return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_->GetNodeName(),
                                                        "the dtype of input %s is different from that of input var.",
                                                        pair.second.c_str()),
                        return ge::GRAPH_FAILED);
    }
    for (const auto& pair : TENSOR_INDEX_LIST) {
        OP_CHECK_IF(CheckSameShape(pair.first, inputStorageShape) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_->GetNodeName(),
                                                        "the shape of input %s is different from that of input var.",
                                                        pair.second.c_str()),
                        return ge::GRAPH_FAILED);
        OP_CHECK_IF(CheckSameDtype(pair.first, inputDtype) != ge::GRAPH_SUCCESS,
                        OP_LOGE(tilingContext_->GetNodeName(),
                                                        "the dtype of input %s is different from that of input var.",
                                                        pair.second.c_str()),
                        return ge::GRAPH_FAILED);
    }

    auto maxGradNormDesc = tilingContext_->GetOptionalInputDesc(OPTIONAL_INPUT_INDEX);
    if (maxGradNormDesc != nullptr) {
        auto maxGradNormDtype = maxGradNormDesc->GetDataType();
        OP_CHECK_IF(
            maxGradNormDtype != inputDtype,
            OP_LOGE(tilingContext_->GetNodeName(),
                                            "Optional input max_grad_norm dtype not match with input var dtype."),
            return ge::GRAPH_FAILED);
    }
    
    auto maxGradNormShape = tilingContext_->GetOptionalInputShape(OPTIONAL_INPUT_INDEX);
    if (maxGradNormShape != nullptr) {
        auto maxGradNormStorageShape = maxGradNormShape->GetStorageShape();
        OP_CHECK_IF(
            maxGradNormStorageShape != inputStorageShape,
            OP_LOGE(tilingContext_->GetNodeName(),
                                            "Optional input max_grad_norm shape not match with input var shape."),
            return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2Tiling::ReadScalarInputs() {
    tilingData_->set_beta1Power(GetScalarValueFloat(tilingContext_, 3));
    tilingData_->set_beta2Power(GetScalarValueFloat(tilingContext_, 4));
    tilingData_->set_lr(GetScalarValueFloat(tilingContext_, 5));
    tilingData_->set_weightDecay(GetScalarValueFloat(tilingContext_, 6));
    tilingData_->set_beta1(GetScalarValueFloat(tilingContext_, 7));
    tilingData_->set_beta2(GetScalarValueFloat(tilingContext_, 8));
    tilingData_->set_epsilon(GetScalarValueFloat(tilingContext_, 9));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2Tiling::CalcTilingParams() {
    auto compileInfo = reinterpret_cast<const ApplyAdamWV2CompileInfo*>(tilingContext_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, compileInfo);
    
    auto inputShape = tilingContext_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputShape);
    totalLength_ = inputShape->GetStorageShape().GetShapeSize();
    
    uint32_t coreNum = compileInfo->coreNum;
    uint32_t ubSize = compileInfo->ubSize;
    
    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    uint32_t typeSize = 4;
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        typeSize = 2;
    }
    
    uint32_t alignNum = 32 / typeSize;
    tilingData_->set_alignNum(alignNum);
    
    uint32_t totalElementPerTile = ubSize / (typeSize * 10);
    totalElementPerTile = (totalElementPerTile / alignNum) * alignNum;
    if (totalElementPerTile == 0) {
        totalElementPerTile = alignNum;
    }
    
    uint32_t usedCoreNum = std::min(coreNum, static_cast<uint32_t>(totalLength_));
    tilingData_->set_usedCoreNum(usedCoreNum);
    
    uint32_t avgElementsPerCore = totalLength_ / usedCoreNum;
    
    uint32_t tileNumPerCore = (avgElementsPerCore + totalElementPerTile - 1) / totalElementPerTile;
    if (tileNumPerCore == 0) {
        tileNumPerCore = 1;
    }
    tilingData_->set_loopNumPerCore(tileNumPerCore);
    tilingData_->set_tileLength(totalElementPerTile);
    tilingData_->set_totalLength(totalLength_);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2Tiling::SetTilingData() {
    OP_LOGD(tilingContext_->GetNodeName(), "Enter SetTilingData");
    
    if (maximizeAttr_) {
        tilingData_->set_maximizeFactor(static_cast<float>(-1.0));
    } else {
        tilingData_->set_maximizeFactor(static_cast<float>(1.0));
    }
    
    auto inputDesc = tilingContext_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, inputDesc);
    ge::DataType input0DType = inputDesc->GetDataType();
    
    int64_t tilingKey = 0;
    if (amsgradAttr_) {
        if (input0DType == ge::DT_FLOAT16) {
            tilingKey = AMSGRAD_FP16_TILING_KEY;
        } else if (input0DType == ge::DT_BF16) {
            tilingKey = AMSGRAD_BF16_TILING_KEY;
        } else if (input0DType == ge::DT_FLOAT) {
            tilingKey = AMSGRAD_FP32_TILING_KEY;
        }
    } else {
        if (input0DType == ge::DT_FLOAT16) {
            tilingKey = FP16_TILING_KEY;
        } else if (input0DType == ge::DT_BF16) {
            tilingKey = BF16_TILING_KEY;
        } else if (input0DType == ge::DT_FLOAT) {
            tilingKey = FP32_TILING_KEY;
        }
    }
    tilingData_->set_tilingKey(tilingKey);

    auto rawTilingData = tilingContext_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, rawTilingData);

    size_t* currentWorkspace = tilingContext_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext_, currentWorkspace);
    currentWorkspace[0] = SYS_WORKSPACE;

    tilingContext_->SetTilingKey(tilingKey);
    tilingContext_->SetBlockDim(tilingData_->get_usedCoreNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ApplyAdamWV2Tiling::RunTiling() {
    if (tilingContext_ == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(CheckShapeAndType() != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext_->GetNodeName(), "Shape and Dtype check failed."),
                    return ge::GRAPH_FAILED);
    
    tilingData_ = tilingContext_->GetTilingData<ApplyAdamWV2TilingData>();
    OP_CHECK_IF((tilingData_ == nullptr), OP_LOGE(tilingContext_, "Get TilingData from context failed"), return ge::GRAPH_FAILED);
    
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

static ge::graphStatus TilingForApplyAdamWV2(gert::TilingContext* context) {
    if (context == nullptr) {
        OP_LOGE("ApplyAdamWV2Tiling", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD("ApplyAdamWV2Tiling", "Enter TilingForApplyAdamWV2");

    OP_LOGD("ApplyAdamWV2Tiling", "Enter new ApplyAdamWV2Tiling");
    ApplyAdamWV2Tiling tiling(context);
    return tiling.RunTiling();
}

ge::graphStatus TilingPrepareForApplyAdamWV2(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ApplyAdamWV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyAdamWV2).Tiling(TilingForApplyAdamWV2).TilingParse<ApplyAdamWV2CompileInfo>(TilingPrepareForApplyAdamWV2);
}  // namespace optiling