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
 * \file pad_v3_grad_tiling_arch35.cpp
 * \brief PadV3Grad tiling implementation for arch35
 */

#include "pad_v3_grad_tiling_arch35.h"
#include "conversion/pad_v3_grad/op_kernel/arch35/pad_v3_grad_tilingkey.h"
#include "op_host/tiling_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/platform_util.h"

namespace optiling {
using namespace Ops::Math::OpTiling;

constexpr int64_t INPUT_X_IDX = 0;
constexpr int64_t INPUT_PADDINGS_IDX = 1;
constexpr int64_t OUTPUT_Y_IDX = 0;
constexpr int64_t ATTR_MODE_IDX = 0;
constexpr int64_t ATTR_PADDING_CONTIGUOUS_IDX = 1;
constexpr size_t RESERVED_WORKSPACE_SIZE = static_cast<size_t>(16 * 1024 * 1024);

static const std::vector<ge::DataType> X_SUPPORT_DTYPE = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
static const std::vector<ge::DataType> PADDINGS_SUPPORT_DTYPE = {ge::DT_INT32, ge::DT_INT64};

ge::graphStatus PadV3GradACTiling::Init()
{
    tilingData_ = context_->GetTilingData<PadV3GradACTilingData>();
    OP_CHECK_IF(tilingData_ == nullptr, OP_LOGE(context_, "tilingData_ is null"), return ge::GRAPH_FAILED);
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
        ubSize_ = ubSizePlatform;
    } else {
        auto compileInfoPtr = reinterpret_cast<const PadV3GradCompileInfoArch35*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    }
    OP_CHECK_IF(coreNum_ == 0, OP_LOGE(context_, "coreNum_ is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize_ == 0, OP_LOGE(context_, "ubSize_ is 0"), return ge::GRAPH_FAILED);
    OP_LOGD(context_, "platform info: coreNum=%u, ubSize=%lu", coreNum_, ubSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::GetShapesAndDtypes()
{
    inputShapePtr_ = context_->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShapePtr_);
    outputShapePtr_ = context_->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShapePtr_);

    const gert::Shape inShapeVal = inputShapePtr_->GetStorageShape();
    inputDimNum_ = static_cast<uint8_t>(inShapeVal.GetDimNum());
    OP_LOGD(context_, "inputDimNum=%u", inputDimNum_);

    if (inputDimNum_ > PAD_V3_GRAD_MAX_DIMS_NUM) {
        OP_LOGE(context_, "inputDimNum %u > max dims %u", inputDimNum_, PAD_V3_GRAD_MAX_DIMS_NUM);
        return ge::GRAPH_FAILED;
    }

    for (uint8_t i = 0; i < inputDimNum_; i++) {
        int64_t dimVal = inShapeVal.GetDim(i);
        if (dimVal < 0) {
            OP_LOGE(context_, "inShape[%u] = %ld < 0", i, dimVal);
            return ge::GRAPH_FAILED;
        }
        inShape_[i] = dimVal;
        if (dimVal == 0) {
            isEmptyTensor_ = true;
        }
    }
    OP_LOGD(context_, "inShape=%s", ToString(inShape_, inputDimNum_).c_str());

    ge::DataType inputDtype = context_->GetInputDesc(INPUT_X_IDX)->GetDataType();
    bool isInputDtypeSupported =
        std::find(X_SUPPORT_DTYPE.begin(), X_SUPPORT_DTYPE.end(), inputDtype) != X_SUPPORT_DTYPE.end();
    OP_CHECK_IF(
        !isInputDtypeSupported, OP_LOGE(context_, "input dtype %d not supported", static_cast<int>(inputDtype)),
        return ge::GRAPH_FAILED);

    ge::DataType paddingsDtype = context_->GetInputDesc(INPUT_PADDINGS_IDX)->GetDataType();
    bool isPaddingsDtypeSupported =
        std::find(PADDINGS_SUPPORT_DTYPE.begin(), PADDINGS_SUPPORT_DTYPE.end(), paddingsDtype) !=
        PADDINGS_SUPPORT_DTYPE.end();
    OP_CHECK_IF(
        !isPaddingsDtypeSupported,
        OP_LOGE(context_, "paddings dtype %d not supported", static_cast<int>(paddingsDtype)), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::GetPaddings()
{
    auto paddingsTensor = context_->GetInputTensor(INPUT_PADDINGS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsTensor);

    ge::DataType paddingsDtype = paddingsTensor->GetDataType();

    int64_t indexCof = 1;
    int64_t indexOffset = inputDimNum_;

    if (paddingContiguous_) {
        indexCof = 2;
        indexOffset = 1;
    }

    if (paddingsDtype == ge::DT_INT32) {
        const int32_t* paddingsValue = paddingsTensor->GetData<int32_t>();
        for (uint8_t i = 0; i < inputDimNum_; i++) {
            paddings_.padFront[i] = static_cast<int64_t>(paddingsValue[i * indexCof]);
            paddings_.padBack[i] = static_cast<int64_t>(paddingsValue[i * indexCof + indexOffset]);
        }
    } else {
        const int64_t* paddingsValue = paddingsTensor->GetData<int64_t>();
        for (uint8_t i = 0; i < inputDimNum_; i++) {
            paddings_.padFront[i] = paddingsValue[i * indexCof];
            paddings_.padBack[i] = paddingsValue[i * indexCof + indexOffset];
        }
    }

    for (uint8_t i = 0; i < inputDimNum_; i++) {
        leftPad_[i] = paddings_.padFront[i];
        rightPad_[i] = paddings_.padBack[i];
        OP_LOGD(context_, "dim[%u]: leftPad=%ld, rightPad=%ld", i, leftPad_[i], rightPad_[i]);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::CheckModeInputParam()
{
    for (uint8_t i = 0; i < dimNum_; i++) {
        int64_t inShapeV = inShape_[i];
        int64_t padFront = leftPad_[i];
        int64_t padBack = rightPad_[i];
        int64_t outShapeV = inShapeV - padFront - padBack;

        if (outShapeV < 0) {
            OP_LOGE(context_, "outShape[%u]=%ld < 0", i, outShapeV);
            return ge::GRAPH_FAILED;
        }

        int64_t leftsubin = padFront - outShapeV;
        int64_t rightsubin = padBack - outShapeV;

        if (padMode_ == TPL_MODE_REFLECT) {
            if (leftsubin + 1 > 0 || rightsubin + 1 > 0) {
                OP_LOGE(context_, "reflect mode: padding exceeds outShape-1 at dim %u", i);
                return ge::GRAPH_FAILED;
            }
        } else if (padMode_ == TPL_MODE_SYMMETRIC || padMode_ == TPL_MODE_CIRCULAR) {
            if (leftsubin > 0 || rightsubin > 0) {
                OP_LOGE(context_, "mode %u: padding exceeds outShape at dim %u", padMode_, i);
                return ge::GRAPH_FAILED;
            }
        } else if (padMode_ == TPL_MODE_EDGE) {
            if (outShapeV == 0 && (padFront != 0 || padBack != 0)) {
                OP_LOGE(context_, "edge mode: outShape=0 but padding!=0 at dim %u", i);
                return ge::GRAPH_FAILED;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

void PadV3GradACTiling::DimensionCollapse()
{
    uint8_t fastDim = 0;
    uint8_t slowDim = 0;

    while (fastDim < inputDimNum_) {
        int64_t collapsedShape = inShape_[fastDim];
        int64_t collapsedPadFront = leftPad_[fastDim];
        int64_t collapsedPadBack = rightPad_[fastDim];
        fastDim++;

        while (fastDim < inputDimNum_ && leftPad_[fastDim] == 0 && rightPad_[fastDim] == 0) {
            collapsedShape *= inShape_[fastDim];
            fastDim++;
        }

        inShape_[slowDim] = collapsedShape;
        leftPad_[slowDim] = collapsedPadFront;
        rightPad_[slowDim] = collapsedPadBack;
        slowDim++;
    }

    dimNum_ = slowDim;
    OP_LOGD(context_, "after DimensionCollapse: dimNum=%u", dimNum_);
}

void PadV3GradACTiling::DimensionCollapseMode()
{
    uint8_t fastDim = 0;
    uint8_t slowDim = 0;

    while (fastDim < inputDimNum_) {
        int64_t outShapeV = inShape_[fastDim] - leftPad_[fastDim] - rightPad_[fastDim];
        if (inShape_[fastDim] == 1 && outShapeV == 1) {
            fastDim++;
            continue;
        }

        int64_t collapsedShape = inShape_[fastDim];
        int64_t collapsedPadFront = leftPad_[fastDim];
        int64_t collapsedPadBack = rightPad_[fastDim];
        fastDim++;

        while (fastDim < inputDimNum_ && leftPad_[fastDim] == 0 && rightPad_[fastDim] == 0) {
            outShapeV = inShape_[fastDim] - leftPad_[fastDim] - rightPad_[fastDim];
            if (inShape_[fastDim] == 1 && outShapeV == 1) {
                fastDim++;
                continue;
            }
            collapsedShape *= inShape_[fastDim];
            fastDim++;
        }

        inShape_[slowDim] = collapsedShape;
        leftPad_[slowDim] = collapsedPadFront;
        rightPad_[slowDim] = collapsedPadBack;
        slowDim++;
    }

    if (slowDim == 0) {
        dimNum_ = 1;
        inShape_[0] = 1;
        leftPad_[0] = 0;
        rightPad_[0] = 0;
    } else {
        dimNum_ = slowDim;
    }
    OP_LOGD(context_, "after DimensionCollapseMode: dimNum=%u", dimNum_);
}

void PadV3GradACTiling::ComputeAfterPaddingsAndStrides()
{
    inShapeSize_ = 1;
    outShapeSize_ = 1;

    for (int32_t i = static_cast<int32_t>(dimNum_) - 1; i >= 0; i--) {
        int64_t outShapeV = inShape_[i] - leftPad_[i] - rightPad_[i];
        if (outShapeV < 0) {
            OP_LOGW(context_, "outShape[%d]=%ld < 0", i, outShapeV);
            outShapeV = 0;
        }
        outShape_[i] = static_cast<uint64_t>(outShapeV);

        inStride_[i] = static_cast<int64_t>(inShapeSize_);
        inShapeSize_ *= static_cast<uint64_t>(inShape_[i]);

        outStride_[i] = static_cast<int64_t>(outShapeSize_);
        outShapeSize_ *= static_cast<uint64_t>(outShape_[i]);
    }

    OP_LOGD(context_, "inShapeSize=%lu, outShapeSize=%lu", inShapeSize_, outShapeSize_);
    OP_LOGD(context_, "inStride=%s", ToString(inStride_, dimNum_).c_str());
    OP_LOGD(context_, "outStride=%s", ToString(outStride_, dimNum_).c_str());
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
    OP_LOGD(context_, "empty tensor collapsed: dimNum=1, inShape[0]=0");
}

void PadV3GradACTiling::DoTilingWithSIMTEdgeCircularConstant()
{
    isBigShape_ = false;
    if (inShapeSize_ > static_cast<uint64_t>(INT32_MAX) || outShapeSize_ > static_cast<uint64_t>(INT32_MAX)) {
        isBigShape_ = true;
    }
    tilingKey_ = GET_TPL_TILING_KEY(padMode_, isBigShape_);
    OP_LOGD(context_, "EdgeCircularConstant mode: isBigShape=%d, tilingKey=%lu", isBigShape_, tilingKey_);
}

void PadV3GradACTiling::DoTilingWithSIMTMirror()
{
    isBigShape_ = false;
    if (inShapeSize_ * 2 + 1 > static_cast<uint64_t>(INT32_MAX) ||
        outShapeSize_ * 2 + 1 > static_cast<uint64_t>(INT32_MAX)) {
        isBigShape_ = true;
    }
    tilingKey_ = GET_TPL_TILING_KEY(padMode_, isBigShape_);
    OP_LOGD(context_, "Mirror mode: isBigShape=%d, tilingKey=%lu", isBigShape_, tilingKey_);
}

void PadV3GradACTiling::FillsAndPrintTilingData()
{
    tilingData_->dimNum = dimNum_;
    for (uint8_t i = 0; i < dimNum_; i++) {
        tilingData_->inShape[i] = static_cast<uint64_t>(inShape_[i]);
        tilingData_->outShape[i] = static_cast<uint64_t>(outShape_[i]);
        tilingData_->inStride[i] = static_cast<uint64_t>(inStride_[i]);
        tilingData_->outStride[i] = static_cast<uint64_t>(outStride_[i]);
        tilingData_->leftPad[i] = leftPad_[i];
        tilingData_->rightPad[i] = rightPad_[i];
    }

    for (uint8_t i = dimNum_; i < PAD_V3_GRAD_MAX_DIMS_NUM; i++) {
        tilingData_->inShape[i] = 0;
        tilingData_->outShape[i] = 0;
        tilingData_->inStride[i] = 0;
        tilingData_->outStride[i] = 0;
        tilingData_->leftPad[i] = 0;
        tilingData_->rightPad[i] = 0;
    }

    OP_LOGI(
        context_, "tilingData: dimNum=%u, inShape=%s, outShape=%s, inStride=%s, outStride=%s, leftPad=%s, rightPad=%s",
        tilingData_->dimNum, ToString(tilingData_->inShape, dimNum_).c_str(),
        ToString(tilingData_->outShape, dimNum_).c_str(), ToString(tilingData_->inStride, dimNum_).c_str(),
        ToString(tilingData_->outStride, dimNum_).c_str(), ToString(tilingData_->leftPad, dimNum_).c_str(),
        ToString(tilingData_->rightPad, dimNum_).c_str());
    OP_LOGI(context_->GetNodeName(), "tilingKey=%lu, modeName=%d, isBigShape=%d", tilingKey_, padMode_, isBigShape_);
}

ge::graphStatus PadV3GradACTiling::GetShapeAttrsInfo()
{
    auto ret = Init();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    ret = GetShapesAndDtypes();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto* mode = attrs->GetAttrPointer<char>(ATTR_MODE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, mode);

    if (strcmp(mode, "constant") == 0) {
        padMode_ = TPL_MODE_CONSTANT;
    } else if (strcmp(mode, "edge") == 0) {
        padMode_ = TPL_MODE_EDGE;
    } else if (strcmp(mode, "reflect") == 0) {
        padMode_ = TPL_MODE_REFLECT;
    } else if (strcmp(mode, "symmetric") == 0) {
        padMode_ = TPL_MODE_SYMMETRIC;
    } else if (strcmp(mode, "circular") == 0) {
        padMode_ = TPL_MODE_CIRCULAR;
    } else {
        OP_LOGE(context_, "unsupported mode: %s", mode);
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context_, "padMode=%u (%s)", padMode_, mode);

    auto* paddingContiguous = attrs->GetAttrPointer<bool>(ATTR_PADDING_CONTIGUOUS_IDX);
    if (paddingContiguous != nullptr) {
        paddingContiguous_ = *paddingContiguous;
    }
    OP_LOGD(context_, "paddingContiguous=%d", paddingContiguous_);

    ret = GetPaddings();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus PadV3GradACTiling::DoOpTiling()
{
    if (padMode_ == TPL_MODE_CONSTANT) {
        DimensionCollapse();
    } else {
        DimensionCollapseMode();
    }

    ComputeAfterPaddingsAndStrides();

    auto ret = CheckModeInputParam();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (isEmptyTensor_) {
        EmptyTensorCollapse();
    }

    if (padMode_ == TPL_MODE_EDGE || padMode_ == TPL_MODE_CIRCULAR || padMode_ == TPL_MODE_CONSTANT) {
        DoTilingWithSIMTEdgeCircularConstant();
    } else {
        DoTilingWithSIMTMirror();
    }

    return ge::GRAPH_SUCCESS;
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
    FillsAndPrintTilingData();
    context_->SetTilingKey(tilingKey_);
    context_->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}

uint64_t PadV3GradACTiling::GetTilingKey() const
{
    return tilingKey_;
}

ge::graphStatus PadV3GradTilingArch35(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "tiling running.");

    const PadV3GradCompileInfoArch35* compileInfo =
        reinterpret_cast<const PadV3GradCompileInfoArch35*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD(context->GetNodeName(), "running arch35 tiling func");
    PadV3GradACTiling tiling(context);
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepare4PadV3GradArch35(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "begin to get compile info for PadV3Grad.");
    auto compileInfo = context->GetCompiledInfo<PadV3GradCompileInfoArch35>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    OP_LOGD(context->GetNodeName(), "PadV3Grad on arch35 no need to parse compile info.");
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null."), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context->GetNodeName(), "coreNum is: %d.", compileInfo->coreNum);
    compileInfo->isAscendc = true;
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    OP_LOGD(context->GetNodeName(), "ubSize is: %ld.", compileInfo->ubSize);
    compileInfo->socVersion = ascendcPlatform.GetSocVersion();
    OP_LOGD(context->GetNodeName(), "TilingPrepare4PadV3Grad GRAPH_SUCCESS.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(PadV3Grad)
    .Tiling(PadV3GradTilingArch35)
    .TilingParse<PadV3GradCompileInfoArch35>(TilingPrepare4PadV3GradArch35);

} // namespace optiling
