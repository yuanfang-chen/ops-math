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
 * \file pad_v3_grad_tiling_arch35.cpp
 * \brief PadV3Grad tiling implementation
 */

#include "pad_v3_grad_tiling_arch35.h"
#include "util/platform_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_api/op_util.h"
#include "register/tilingdata_base.h"
#include <climits>
#include <string>

using namespace AscendC;

namespace optiling {

constexpr int64_t INPUT_X_IDX = 0;
constexpr int64_t INPUT_PADDINGS_IDX = 1;
constexpr int64_t OUTPUT_Y_IDX = 0;
constexpr int64_t ATTR_MODE_IDX = 0;
constexpr int64_t ATTR_PADDINGS_CONTIGUOUS_IDX = 1;
constexpr size_t RESERVED_WORKSPACE_SIZE = static_cast<size_t>(16 * 1024 * 1024);

ge::graphStatus PadV3GradACTiling::Init()
{
    tilingData_ = context_->GetTilingData<PadV3GradACTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<int64_t>(ubSizePlatform);
    } else {
        auto compileInfoPtr = reinterpret_cast<const PadV3GradCompileInfoArch35*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::GetShapesAndDtypes()
{
    auto inShapePtr = context_->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inShapePtr);
    inShapeVal_ = inShapePtr->GetStorageShape();

    dimNum_ = static_cast<uint8_t>(inShapeVal_.GetDimNum());
    OP_CHECK_IF(
        dimNum_ > PAD_MAX_DIMS_NUM,
        OP_LOGE(context_->GetNodeName(), "dimNum %u exceeds max %lu", dimNum_, PAD_MAX_DIMS_NUM),
        return ge::GRAPH_FAILED);

    for (uint8_t i = 0; i < dimNum_; i++) {
        int64_t dim = inShapeVal_.GetDim(i);
        OP_CHECK_IF(
            dim < 0, OP_LOGE(context_->GetNodeName(), "dim[%u] is negative: %ld", i, dim), return ge::GRAPH_FAILED);
        inShape_[i] = static_cast<uint64_t>(dim);
        if (dim == 0) {
            isEmptyTensor_ = true;
        }
    }

    auto paddingsTensor = context_->GetInputTensor(INPUT_PADDINGS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsTensor);
    // paddingsShape_ = paddingsTensor->GetShape();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::GetAttrsInfo()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    const char* mode = attrs->GetAttrPointer<char>(ATTR_MODE_IDX);
    if (mode == nullptr) {
        padMode_ = TPL_MODE_REFLECT;
    } else {
        std::string modeStr(mode);
        if (modeStr == "constant") {
            padMode_ = TPL_MODE_CONSTANT;
        } else if (modeStr == "edge") {
            padMode_ = TPL_MODE_EDGE;
        } else if (modeStr == "reflect") {
            padMode_ = TPL_MODE_REFLECT;
        } else if (modeStr == "symmetric") {
            padMode_ = TPL_MODE_SYMMETRIC;
        } else if (modeStr == "circular") {
            padMode_ = TPL_MODE_CIRCULAR;
        } else {
            OP_LOGE(context_->GetNodeName(), "Unsupported mode: %s", modeStr.c_str());
            return ge::GRAPH_FAILED;
        }
    }

    const bool* paddingContiguousPtr = attrs->GetAttrPointer<bool>(ATTR_PADDINGS_CONTIGUOUS_IDX);
    paddingContiguous_ = (paddingContiguousPtr == nullptr) ? true : *paddingContiguousPtr;

    return ge::GRAPH_SUCCESS;
}

template <typename T>
void PadV3GradACTiling::GetPaddingsValue(const gert::Tensor* paddingsTensor)
{
    const T* paddingsData = paddingsTensor->GetData<T>();
    // size_t paddingsSize = paddingsTensor->GetShapeSize();
    int64_t paddingsSize = paddingsTensor->GetShapeSize();

    paddings_.dimNum = dimNum_;

    if (paddingContiguous_) {
        for (int8_t i = 0; i < dimNum_ && i * 2 + 1 < paddingsSize; i++) {
            paddings_.leftPad[i] = static_cast<int64_t>(paddingsData[i * 2]);
            paddings_.rightPad[i] = static_cast<int64_t>(paddingsData[i * 2 + 1]);
        }
    } else {
        for (int8_t i = 0; i < dimNum_ && i < paddingsSize; i++) {
            paddings_.leftPad[i] = static_cast<int64_t>(paddingsData[i]);
        }
        for (int8_t i = 0; i < dimNum_ && (dimNum_ + i) < paddingsSize; i++) {
            paddings_.rightPad[i] = static_cast<int64_t>(paddingsData[dimNum_ + i]);
        }
    }

    for (uint8_t i = 0; i < dimNum_; i++) {
        leftPad_[i] = paddings_.leftPad[i];
        rightPad_[i] = paddings_.rightPad[i];
    }
}

ge::graphStatus PadV3GradACTiling::GetPaddings()
{
    auto paddingsTensor = context_->GetInputTensor(INPUT_PADDINGS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsTensor);

    auto paddingsDesc = context_->GetInputDesc(INPUT_PADDINGS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsDesc);
    ge::DataType paddingsDtype = paddingsDesc->GetDataType();

    if (paddingsDtype == ge::DT_INT32) {
        GetPaddingsValue<int32_t>(paddingsTensor);
    } else if (paddingsDtype == ge::DT_INT64) {
        GetPaddingsValue<int64_t>(paddingsTensor);
    } else {
        // OP_LOGE(
        //     context_->GetNodeName(), "Unsupported paddings dtype: %s",
        //     ge::TypeUtils::DataTypeToSerialString(paddingsDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

void PadV3GradACTiling::DimensionCollapse()
{
    uint8_t newDimNum = 0;
    uint64_t mergedShape[PAD_MAX_DIMS_NUM] = {0};
    int64_t mergedLeftPad[PAD_MAX_DIMS_NUM] = {0};
    int64_t mergedRightPad[PAD_MAX_DIMS_NUM] = {0};

    uint64_t currentMergeSize = 1;
    bool inMergeZone = false;

    for (uint8_t i = 0; i < dimNum_; i++) {
        if (leftPad_[i] == 0 && rightPad_[i] == 0) {
            if (!inMergeZone) {
                inMergeZone = true;
                currentMergeSize = inShape_[i];
            } else {
                currentMergeSize *= inShape_[i];
            }
            if (i == dimNum_ - 1 || leftPad_[i + 1] != 0 || rightPad_[i + 1] != 0) {
                mergedShape[newDimNum] = currentMergeSize;
                mergedLeftPad[newDimNum] = 0;
                mergedRightPad[newDimNum] = 0;
                newDimNum++;
                inMergeZone = false;
            }
        } else {
            if (inMergeZone) {
                mergedShape[newDimNum] = currentMergeSize;
                mergedLeftPad[newDimNum] = 0;
                mergedRightPad[newDimNum] = 0;
                newDimNum++;
                inMergeZone = false;
            }
            mergedShape[newDimNum] = inShape_[i];
            mergedLeftPad[newDimNum] = leftPad_[i];
            mergedRightPad[newDimNum] = rightPad_[i];
            newDimNum++;
        }
    }

    if (newDimNum == 0) {
        newDimNum = 1;
        mergedShape[0] = 1;
        mergedLeftPad[0] = 0;
        mergedRightPad[0] = 0;
    }

    dimNum_ = newDimNum;
    for (uint8_t i = 0; i < dimNum_; i++) {
        inShape_[i] = mergedShape[i];
        leftPad_[i] = mergedLeftPad[i];
        rightPad_[i] = mergedRightPad[i];
    }
}

void PadV3GradACTiling::DimensionCollapseMode()
{
    uint8_t newDimNum = 0;
    uint64_t newShape[PAD_MAX_DIMS_NUM] = {0};
    int64_t newLeftPad[PAD_MAX_DIMS_NUM] = {0};
    int64_t newRightPad[PAD_MAX_DIMS_NUM] = {0};

    for (uint8_t i = 0; i < dimNum_; i++) {
        if (inShape_[i] == 1 && (inShape_[i] + leftPad_[i] + rightPad_[i]) == 1) {
            continue;
        }
        newShape[newDimNum] = inShape_[i];
        newLeftPad[newDimNum] = leftPad_[i];
        newRightPad[newDimNum] = rightPad_[i];
        newDimNum++;
    }

    if (newDimNum == 0) {
        newDimNum = 1;
        newShape[0] = 1;
        newLeftPad[0] = 0;
        newRightPad[0] = 0;
    }

    uint8_t finalDimNum = 0;
    uint64_t finalShape[PAD_MAX_DIMS_NUM] = {0};
    int64_t finalLeftPad[PAD_MAX_DIMS_NUM] = {0};
    int64_t finalRightPad[PAD_MAX_DIMS_NUM] = {0};

    uint64_t currentMergeSize = 1;
    bool inMergeZone = false;

    for (uint8_t i = 0; i < newDimNum; i++) {
        if (newLeftPad[i] == 0 && newRightPad[i] == 0) {
            if (!inMergeZone) {
                inMergeZone = true;
                currentMergeSize = newShape[i];
            } else {
                currentMergeSize *= newShape[i];
            }
            if (i == newDimNum - 1 || newLeftPad[i + 1] != 0 || newRightPad[i + 1] != 0) {
                finalShape[finalDimNum] = currentMergeSize;
                finalLeftPad[finalDimNum] = 0;
                finalRightPad[finalDimNum] = 0;
                finalDimNum++;
                inMergeZone = false;
            }
        } else {
            if (inMergeZone) {
                finalShape[finalDimNum] = currentMergeSize;
                finalLeftPad[finalDimNum] = 0;
                finalRightPad[finalDimNum] = 0;
                finalDimNum++;
                inMergeZone = false;
            }
            finalShape[finalDimNum] = newShape[i];
            finalLeftPad[finalDimNum] = newLeftPad[i];
            finalRightPad[finalDimNum] = newRightPad[i];
            finalDimNum++;
        }
    }

    if (finalDimNum == 0) {
        finalDimNum = 1;
        finalShape[0] = 1;
        finalLeftPad[0] = 0;
        finalRightPad[0] = 0;
    }

    dimNum_ = finalDimNum;
    for (uint8_t i = 0; i < dimNum_; i++) {
        inShape_[i] = finalShape[i];
        leftPad_[i] = finalLeftPad[i];
        rightPad_[i] = finalRightPad[i];
    }
}

ge::graphStatus PadV3GradACTiling::ComputeAfterPaddingsAndStrides()
{
    inShapeSize_ = 1;
    outShapeSize_ = 1;

    for (int i = dimNum_ - 1; i >= 0; i--) {
        int64_t outDim = static_cast<int64_t>(inShape_[i]) - leftPad_[i] - rightPad_[i];
        OP_CHECK_IF(
            outDim < 0, OP_LOGE(context_->GetNodeName(), "outDim[%d] is negative: %ld", i, outDim),
            return ge::GRAPH_FAILED);

        outShape_[i] = static_cast<uint64_t>(outDim);
        inStride_[i] = inShapeSize_;
        outStride_[i] = outShapeSize_;

        inShapeSize_ *= inShape_[i];
        outShapeSize_ *= outShape_[i];
    }
    return ge::GRAPH_SUCCESS;
}

void PadV3GradACTiling::EmptyTensorCollapse()
{
    dimNum_ = 1;
    inShape_[0] = 0;
    outShape_[0] = outShapeSize_;
    inStride_[0] = 1;
    outStride_[0] = 1;
    leftPad_[0] = 0;
    rightPad_[0] = 0;
}

ge::graphStatus PadV3GradACTiling::CheckModeInputParam()
{
    for (uint8_t i = 0; i < dimNum_; i++) {
        uint64_t outDim = outShape_[i];
        int64_t left = leftPad_[i];
        int64_t right = rightPad_[i];

        if (padMode_ == TPL_MODE_REFLECT) {
            OP_CHECK_IF(
                left > static_cast<int64_t>(outDim - 1),
                OP_LOGE(context_->GetNodeName(), "reflect mode: leftPad[%u]=%ld > outDim-1=%lu", i, left, outDim - 1),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                right > static_cast<int64_t>(outDim - 1),
                OP_LOGE(context_->GetNodeName(), "reflect mode: rightPad[%u]=%ld > outDim-1=%lu", i, right, outDim - 1),
                return ge::GRAPH_FAILED);
        } else if (padMode_ == TPL_MODE_SYMMETRIC) {
            OP_CHECK_IF(
                left > static_cast<int64_t>(outDim),
                OP_LOGE(context_->GetNodeName(), "symmetric mode: leftPad[%u]=%ld > outDim=%lu", i, left, outDim),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                right > static_cast<int64_t>(outDim),
                OP_LOGE(context_->GetNodeName(), "symmetric mode: rightPad[%u]=%ld > outDim=%lu", i, right, outDim),
                return ge::GRAPH_FAILED);
        } else if (padMode_ == TPL_MODE_CIRCULAR) {
            OP_CHECK_IF(
                left > static_cast<int64_t>(outDim),
                OP_LOGE(context_->GetNodeName(), "circular mode: leftPad[%u]=%ld > outDim=%lu", i, left, outDim),
                return ge::GRAPH_FAILED);
            OP_CHECK_IF(
                right > static_cast<int64_t>(outDim),
                OP_LOGE(context_->GetNodeName(), "circular mode: rightPad[%u]=%ld > outDim=%lu", i, right, outDim),
                return ge::GRAPH_FAILED);
        } else if (padMode_ == TPL_MODE_EDGE) {
            if (outDim == 0) {
                OP_CHECK_IF(
                    left != 0 || right != 0,
                    OP_LOGE(context_->GetNodeName(), "edge mode: outDim=0 but padding not zero"),
                    return ge::GRAPH_FAILED);
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

void PadV3GradACTiling::DoTilingWithSIMTLarge()
{
    isBigShape_ = false;
    if (inShapeSize_ > static_cast<uint64_t>(INT32_MAX) || outShapeSize_ > static_cast<uint64_t>(INT32_MAX)) {
        isBigShape_ = true;
    }
}

void PadV3GradACTiling::FillsAndPrintTilingData()
{
    tilingData_->dimNum = dimNum_;
    for (uint8_t i = 0; i < PAD_MAX_DIMS_NUM; i++) {
        if (i < dimNum_) {
            tilingData_->inShape[i] = inShape_[i];
            tilingData_->outShape[i] = outShape_[i];
            tilingData_->inStride[i] = inStride_[i];
            tilingData_->outStride[i] = outStride_[i];
            tilingData_->leftPad[i] = leftPad_[i];
            tilingData_->rightPad[i] = rightPad_[i];
        } else {
            tilingData_->inShape[i] = 0;
            tilingData_->outShape[i] = 0;
            tilingData_->inStride[i] = 0;
            tilingData_->outStride[i] = 0;
            tilingData_->leftPad[i] = 0;
            tilingData_->rightPad[i] = 0;
        }
    }

    OP_LOGD(
        context_->GetNodeName(),
        "PadV3Grad tiling: dimNum=%u, padMode=%u, isBigShape=%d, inShapeSize=%lu, outShapeSize=%lu", dimNum_, padMode_,
        isBigShape_, inShapeSize_, outShapeSize_);
    OP_LOGD(context_->GetNodeName(), "inShape: %s", ToString(tilingData_->inShape, dimNum_).c_str());
    OP_LOGD(context_->GetNodeName(), "outShape: %s", ToString(tilingData_->outShape, dimNum_).c_str());
    OP_LOGD(context_->GetNodeName(), "inStride: %s", ToString(tilingData_->inStride, dimNum_).c_str());
    OP_LOGD(context_->GetNodeName(), "outStride: %s", ToString(tilingData_->outStride, dimNum_).c_str());
    OP_LOGD(context_->GetNodeName(), "leftPad: %s", ToString(tilingData_->leftPad, dimNum_).c_str());
    OP_LOGD(context_->GetNodeName(), "rightPad: %s", ToString(tilingData_->rightPad, dimNum_).c_str());
}

ge::graphStatus PadV3GradACTiling::GetWorkspaceSize()
{
    auto workSpaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaces);
    workSpaces[0] = RESERVED_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::PostTiling()
{
    context_->SetBlockDim(1);
    context_->SetTilingKey(tilingKey_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::DoTiling()
{
    OP_LOGI(context_->GetNodeName(), "PadV3Grad DoTiling start.");

    auto ret = Init();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = GetPlatformInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = GetShapesAndDtypes();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = GetAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = GetPaddings();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (padMode_ == TPL_MODE_CONSTANT) {
        DimensionCollapse();
    } else {
        DimensionCollapseMode();
    }

    ret = ComputeAfterPaddingsAndStrides();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = CheckModeInputParam();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (isEmptyTensor_) {
        EmptyTensorCollapse();
    }

    DoTilingWithSIMTLarge();

    tilingKey_ = GET_TPL_TILING_KEY(padMode_, isBigShape_);

    FillsAndPrintTilingData();

    ret = GetWorkspaceSize();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = PostTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    OP_LOGI(context_->GetNodeName(), "PadV3Grad DoTiling end, tilingKey=%lu.", tilingKey_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradGradArch35(gert::TilingContext* context)
{
    PadV3GradACTiling tiling(context);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepare4PadV3GradArch35(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to get compile info for PadV3Grad.");
    auto compileInfo = context->GetCompiledInfo<PadV3GradCompileInfoArch35>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context->GetNodeName(), "coreNum is: %d.", compileInfo->coreNum);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    OP_LOGD(context->GetNodeName(), "ubSize is: %ld.", compileInfo->ubSize);

    OP_LOGD(context->GetNodeName(), "TilingPrepare4PadV3Grad GRAPH_SUCCESS.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PadV3Grad)
    .Tiling(PadV3GradGradArch35)
    .TilingParse<PadV3GradCompileInfoArch35>(TilingPrepare4PadV3GradArch35);

} // namespace optiling
