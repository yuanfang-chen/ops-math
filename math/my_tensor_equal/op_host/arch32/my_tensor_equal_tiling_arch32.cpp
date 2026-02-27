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
 * \file my_tensor_equal_tiling_arch32.cpp
 * \brief MyTensorEqual tiling implementation for Ascend910B
 */

#include "my_tensor_equal_tiling_arch32.h"

namespace optiling {

ge::graphStatus MyTensorEqualTiling::DoTiling()
{
    OP_LOGD(opName_, "MyTensorEqualTiling DoTiling start.");
    
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    
    if (GetShapeAttrsInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    
    if (!IsCapable()) {
        OP_LOGE(opName_, "IsCapable check failed.");
        return ge::GRAPH_FAILED;
    }
    
    if (DoOpTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    
    if (DoLibApiTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    
    if (GetWorkspaceSize() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    
    if (PostTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    
    DumpTilingInfo();
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyTensorEqualTiling::GetPlatformInfo()
{
    OP_LOGD(opName_, "MyTensorEqualTiling GetPlatformInfo.");
    auto compileInfo = reinterpret_cast<const MyTensorEqualCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);

    totalCoreNum_ = compileInfo->totalCoreNum;
    ubSize_ = compileInfo->ubSizePlatForm;
    OP_CHECK_IF((ubSize_ <= 0),
                    OP_LOGE(opName_, "ub size is invalid."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyTensorEqualTiling::CheckDType()
{
    auto inputXDesc = context_->GetInputDesc(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXDesc);
    inputXDType_ = inputXDesc->GetDataType();
    int64_t inputXDTypeSize = ge::GetSizeByDataType(inputXDType_);
    OP_CHECK_IF(inputXDTypeSize <= 0, OP_LOGE(opName_, "get input x dtype size fail."),
                    return ge::GRAPH_FAILED);

    auto inputYDesc = context_->GetInputDesc(INPUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputYDesc);
    inputYDType_ = inputYDesc->GetDataType();
    int64_t inputYDTypeSize = ge::GetSizeByDataType(inputYDType_);
    OP_CHECK_IF(inputYDTypeSize <= 0, OP_LOGE(opName_, "get input y dtype size fail."),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(inputXDType_ != inputYDType_,
                    OP_LOGE(opName_,
                    "The dtype of input x and input y could not be different, please check."),
                    return ge::GRAPH_FAILED);

    OP_CHECK_IF(INPUT_SUPPORT_DTYPE_SET.count(inputXDType_) == 0,
    OP_LOGE(opName_,
        "Input dtype only support float16, float32, bfloat16, int8, uint8, int32, uint32, int16, uint16, int64, uint64, bool currently, please check."),
        return ge::GRAPH_FAILED);    
    
    auto outputDesc = context_->GetOutputDesc(OUTPUT_Z);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    outputDType_ = outputDesc->GetDataType();
    OP_CHECK_IF(outputDType_ != ge::DataType::DT_BOOL, 
                    OP_LOGE(opName_, "output z dtype should be BOOL, please check."),
                    return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyTensorEqualTiling::GetShapeAttrsInfo()
{
    OP_LOGD(opName_, "MyTensorEqualTiling GetShapeAttrsInfo.");

    auto inputXShapePtr = context_->GetInputShape(INPUT_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXShapePtr);
    auto inputXShape = inputXShapePtr->GetStorageShape();
    auto inputYShapePtr = context_->GetInputShape(INPUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputYShapePtr);
    auto inputYShape = inputYShapePtr->GetStorageShape();

    if (CheckDType() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    int64_t inputXDTypeSize = ge::GetSizeByDataType(inputXDType_);
    inputDtypeSize_ = inputXDTypeSize;
    inputShapeSize_ = inputXShape.GetShapeSize();
    vRegSize_ = Ops::Base::GetVRegSize(context_);
    
    tilingKey_ = NORMAL_SHAPE_TILINGKEY;
    if (inputXShape.GetShapeSize() == 0 || inputYShape.GetShapeSize() == 0) {
        tilingKey_ = EMPTY_SHAPE_TILINGKEY;
    }
    tilingKey_ = inputXShape != inputYShape ? DIFFER_SHAPE_TILINGKEY : tilingKey_;

    return ge::GRAPH_SUCCESS;
}

bool MyTensorEqualTiling::IsCapable()
{
    return true;
}

ge::graphStatus MyTensorEqualTiling::DoOpTiling()
{
    OP_LOGD(opName_, "MyTensorEqualTiling DoOpTiling.");

    int64_t vRegFactor = Ops::Base::CeilDiv(vRegSize_, inputDtypeSize_);
    int64_t perCoreProcessTemp = Ops::Base::CeilDiv(inputShapeSize_, totalCoreNum_);
    int64_t perCoreProcess = std::max(perCoreProcessTemp, MIN_CORE_PROCESS);
    perCoreProcess = Ops::Base::CeilAlign(perCoreProcess, vRegFactor);
    usedCoreNum_ = Ops::Base::CeilDiv(inputShapeSize_, perCoreProcess);
    if (tilingKey_ == DIFFER_SHAPE_TILINGKEY || tilingKey_ == EMPTY_SHAPE_TILINGKEY) {
        usedCoreNum_ = SINGLE_CORE;
    }
    int64_t perCoreUbFactor = Ops::Base::CeilDiv(inputShapeSize_, usedCoreNum_);
    perCoreProcess = Ops::Base::CeilAlign(perCoreUbFactor, vRegFactor);
    int64_t tailCoreUbFactor = inputShapeSize_ - (usedCoreNum_ - 1) * perCoreUbFactor;

    int64_t bytesPerElement = inputDtypeSize_ * DOUBLE_BUFFER * DOUBLE_INPUT
                            + sizeof(int16_t) * DOUBLE_INPUT
                            + sizeof(uint8_t)
                            + sizeof(uint32_t);
    int64_t maxUbAvailable = (ubSize_ - RESERVED_UB_SIZE) / bytesPerElement;

    ubFactor_ = perCoreUbFactor >= maxUbAvailable ? maxUbAvailable : perCoreUbFactor;
    ubFactor_ = std::min(ubFactor_, MAX_REDUCE_LENGTH);
    ubFactor_ = std::max(ubFactor_, static_cast<int64_t>(1));
    perCoreLoopTimes_ = Ops::Base::CeilDiv(perCoreUbFactor, ubFactor_);
    perCoreLoopTimes_ = std::max(perCoreLoopTimes_, static_cast<int64_t>(1));
    perCoreTailFactor_ = perCoreUbFactor - (perCoreLoopTimes_ - 1) * ubFactor_;
    if (perCoreTailFactor_ > ubFactor_) {
        perCoreLoopTimes_++;
        perCoreTailFactor_ = perCoreUbFactor - (perCoreLoopTimes_ - 1) * ubFactor_;
    }
    perCoreTailFactor_ = std::max(perCoreTailFactor_, static_cast<int64_t>(1));

    tailCoreLoopTimes_ = Ops::Base::CeilDiv(tailCoreUbFactor, ubFactor_);
    tailCoreLoopTimes_ = std::max(tailCoreLoopTimes_, static_cast<int64_t>(1));
    tailCoreTailFactor_ = tailCoreUbFactor - (tailCoreLoopTimes_ - 1) * ubFactor_;
    if (tailCoreTailFactor_ > ubFactor_) {
        tailCoreLoopTimes_++;
        tailCoreTailFactor_ = tailCoreUbFactor - (tailCoreLoopTimes_ - 1) * ubFactor_;
    }
    tailCoreTailFactor_ = std::max(tailCoreTailFactor_, static_cast<int64_t>(1));

    SetTilingData();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyTensorEqualTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t MyTensorEqualTiling::GetTilingKey() const
{
    OP_LOGD(opName_, "MyTensorEqualTiling GetTilingKey.");
    return static_cast<uint64_t>(tilingKey_);
}

ge::graphStatus MyTensorEqualTiling::GetWorkspaceSize()
{
    OP_LOGD(opName_, "MyTensorEqualTiling GetWorkspaceSize.");
    size_t *workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SAVE_SIZE;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MyTensorEqualTiling::PostTiling()
{
    OP_LOGD(opName_, "MyTensorEqualTiling PostTiling.");

    auto res = context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    OP_CHECK_IF(
        (res != ge::GRAPH_SUCCESS),
        OP_LOGE(opName_, "SetBlockDim failed."),
        return ge::GRAPH_FAILED);
    context_->SetScheduleMode(1);
    context_->SetTilingKey(tilingKey_);
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                             context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void MyTensorEqualTiling::SetTilingData()
{
    OP_LOGD(opName_, "MyTensorEqualTiling SetTilingData.");
    tilingData_.set_inputShapeSize(inputShapeSize_);
    tilingData_.set_inputDtypeSize(inputDtypeSize_);
    tilingData_.set_usedCoreNum(usedCoreNum_);
    tilingData_.set_ubSize(ubSize_);
    tilingData_.set_ubFactor(ubFactor_);
    tilingData_.set_perCoreLoopTimes(perCoreLoopTimes_);
    tilingData_.set_tailCoreLoopTimes(tailCoreLoopTimes_);
    tilingData_.set_perCoreTailFactor(perCoreTailFactor_);
    tilingData_.set_tailCoreTailFactor(tailCoreTailFactor_);
    tilingData_.set_tilingKey(tilingKey_);
}

void MyTensorEqualTiling::DumpTilingInfo()
{
    std::ostringstream info;

    info << "inputShapeSize: " << tilingData_.get_inputShapeSize();
    info << ", inputDtypeSize: " << tilingData_.get_inputDtypeSize();
    info << ", usedCoreNum: " << tilingData_.get_usedCoreNum();
    info << ", ubSize: " << tilingData_.get_ubSize();
    info << ", ubFactor: " << tilingData_.get_ubFactor();
    info << ", perCoreLoopTimes: " << tilingData_.get_perCoreLoopTimes();
    info << ", tailCoreLoopTimes: " << tilingData_.get_tailCoreLoopTimes();
    info << ", perCoreTailFactor: " << tilingData_.get_perCoreTailFactor();
    info << ", tailCoreTailFactor: " << tilingData_.get_tailCoreTailFactor();
    info << ", tilingKey: " << tilingData_.get_tilingKey();
    
    OP_LOGI(opName_, "%s", info.str().c_str());
}

ge::graphStatus Tiling4MyTensorEqual(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MyTensorEqual", "The context is nullptr.");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = reinterpret_cast<const MyTensorEqualCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    OP_LOGD(context->GetNodeName(), "Tiling MyTensorEqual start");
    MyTensorEqualTiling tilingObj(context);
    return tilingObj.DoTiling();
}

ge::graphStatus TilingPrepare4MyTensorEqual(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE("MyTensorEqual", "The context is nullptr.");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context->GetNodeName(), "Tiling Prepare For MyTensorEqual start");

    auto compileInfo = context->GetCompiledInfo<MyTensorEqualCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get ub size"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MyTensorEqual)
    .Tiling(Tiling4MyTensorEqual)
    .TilingParse<MyTensorEqualCompileInfo>(TilingPrepare4MyTensorEqual);

}  // namespace optiling
