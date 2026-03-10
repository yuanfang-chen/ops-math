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
 * \brief pad v3 grad tiling cpp
 */

#include "pad_v3_grad_tiling_arch35.h"
#include "tiling/tiling_api.h"
#include "util/platform_util.h"
#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

using namespace AscendC;

namespace optiling {

static constexpr size_t PADDINGS_IDX = 1;
static constexpr size_t PAIR = 2;
static constexpr uint8_t MAX_DIM_NUM = 8;

static constexpr uint64_t CONSTANT_SIMT_BRANCH = 20000;
static constexpr uint64_t REFLECT_SIMT_BRANCH = 21000;
static constexpr uint64_t SYMMETRIC_SIMT_BRANCH = 22000;
static constexpr uint64_t EDGE_SIMT_BRANCH = 23000;
static constexpr uint64_t CIRCULAR_SIMT_BRANCH = 24000;

static const std::unordered_map<ge::DataType, uint16_t> DATA_TYPE_TO_BYTES{
    {ge::DataType::DT_INT8, 1},   {ge::DataType::DT_UINT8, 1},   {ge::DataType::DT_INT16, 2},
    {ge::DataType::DT_UINT16, 2}, {ge::DataType::DT_FLOAT16, 2}, {ge::DataType::DT_BF16, 2},
    {ge::DataType::DT_FLOAT, 4},  {ge::DataType::DT_INT32, 4},   {ge::DataType::DT_INT64, 8},
    {ge::DataType::DT_UINT32, 4}, {ge::DataType::DT_UINT64, 8},  {ge::DataType::DT_DOUBLE, 8},
    {ge::DataType::DT_BOOL, 1}};

template <typename T>
void GetPaddingsToShapeGrad(const gert::Tensor* paddingsTensor, paddingInfoGrad& paddings, bool paddingContiguous)
{
    const T* paddingsValue = paddingsTensor->GetData<T>();
    const size_t paddingsNum = paddingsTensor->GetShapeSize();
    size_t inputDimNum = paddingsNum / PAIR;
    paddings.padFront.SetDimNum(inputDimNum);
    paddings.padBack.SetDimNum(inputDimNum);
    size_t indexCof = 1;
    size_t indexOffset = inputDimNum;
    if (paddingContiguous) {
        indexCof = PAIR;
        indexOffset = 1;
    }
    for (size_t i = 0; i < inputDimNum; ++i) {
        paddings.padFront.SetDim(i, paddingsValue[i * indexCof]);
        paddings.padBack.SetDim(i, paddingsValue[i * indexCof + indexOffset]);
    }
}

ge::GraphStatus PadV3GradACTiling::CheckParam()
{
    OP_LOGD(context_, "Start PadV3GradACTiling CheckParam.");
    auto const attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto* mode = attrs->GetAttrPointer<char>(0);
    if (mode) {
        if (!strcmp(mode, "edge")) {
            padMode_ = ModeNum::EDGE;
        } else if (!strcmp(mode, "reflect")) {
            padMode_ = ModeNum::REFLECT;
        } else if (!strcmp(mode, "symmetric")) {
            padMode_ = ModeNum::SYMMETRIC;
        } else if (!strcmp(mode, "circular")) {
            padMode_ = ModeNum::CIRCULAR;
        } else if (!strcmp(mode, "constant")) {
            padMode_ = ModeNum::CONSTANT;
        }
    }
    auto* paddingContiguous = attrs->GetAttrPointer<bool>(1);
    bool paddingContiguous_ = false;
    if (paddingContiguous) {
        paddingContiguous_ = *paddingContiguous;
    }
    auto const inShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inShape);
    auto const inShapeVal = inShape->GetStorageShape();
    dimNum_ = inShapeVal.GetDimNum();
    if (dimNum_ > MAX_DIM_NUM) {
        OP_LOGE(context_, "input shape dim should <= 8, please check.");
        return ge::GRAPH_FAILED;
    }
    inputRank_ = dimNum_;
    for (uint16_t i = 0; i < dimNum_; ++i) {
        if (inShapeVal.GetDim(i) < 0) {
            OP_LOGE(context_, "Input shape should >= 0, please check");
            return ge::GRAPH_FAILED;
        }
        tilingData_->inShape[i] = inShapeVal.GetDim(i);
    }
    auto inputTensor = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputTensor);
    paramsDtype_ = inputTensor->GetDataType();
    dtypeBytes_ = GetSizeByDataType(paramsDtype_);
    const gert::Tensor* paddingsTensor = context_->GetInputTensor(PADDINGS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsTensor);
    ge::DataType paddingsDtype = paddingsTensor->GetDataType();
    switch (paddingsDtype) {
        case ge::DT_INT32: {
            GetPaddingsToShapeGrad<int32_t>(paddingsTensor, paddings_, paddingContiguous_);
            break;
        }
        case ge::DT_INT64: {
            GetPaddingsToShapeGrad<int64_t>(paddingsTensor, paddings_, paddingContiguous_);
            break;
        }
        default:
            OP_LOGE(
                context_, "Paddings only support [int32, int64]. but is %s",
                Ops::Base::ToString(paddingsDtype).c_str());
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::GraphStatus PadV3GradACTiling::MergeAxis()
{
    OP_LOGD(context_, "Start PadV3GradACTiling MergeAxis.");
    uint16_t fastDim = 0;
    uint16_t slowDim = 0;
    uint8_t originalRank = dimNum_;
    while (fastDim < originalRank) {
        int64_t padFront = paddings_.padFront.GetDim(fastDim);
        int64_t padBack = paddings_.padBack.GetDim(fastDim);
        uint64_t collapsedShape = tilingData_->inShape[fastDim];
        int64_t collapsedPadFront = paddings_.padFront.GetDim(fastDim);
        int64_t collapsedPadBack = paddings_.padBack.GetDim(fastDim);
        fastDim++;
        while (fastDim < originalRank &&
               (0 == paddings_.padFront.GetDim(fastDim) && 0 == paddings_.padBack.GetDim(fastDim))) {
            collapsedShape *= tilingData_->inShape[fastDim];
            collapsedPadFront *= tilingData_->inShape[fastDim];
            collapsedPadBack *= tilingData_->inShape[fastDim];
            fastDim++;
            dimNum_--;
        }
        tilingData_->inShape[slowDim] = collapsedShape;
        tilingData_->leftPad[slowDim] = collapsedPadFront;
        rightPad_[slowDim] = collapsedPadBack;
        ++slowDim;
    }
    if (dimNum_ == 0) {
        tilingData_->inShape[0] = 1;
        tilingData_->leftPad[0] = 0;
        rightPad_[0] = 0;
        dimNum_ = 1;
    }
    inShapeSize_ = 1UL;
    outShapeSize_ = 1UL;
    for (int64_t i = dimNum_ - 1; i >= 0; --i) {
        tilingData_->outShape[i] = tilingData_->inShape[i] + tilingData_->leftPad[i] + rightPad_[i];
        tilingData_->inStride[i] = inShapeSize_;
        inShapeSize_ *= tilingData_->inShape[i];
        tilingData_->outStride[i] = outShapeSize_;
        outShapeSize_ *= tilingData_->outShape[i];
    }
    return ge::GRAPH_SUCCESS;
}

void PadV3GradACTiling::DoTilingWithSIMT()
{
    OP_LOGD(context_, "Start PadV3GradACTiling DoTilingWithSIMT.");
    switch (padMode_) {
        case ModeNum::CONSTANT:
            tilingKey_ = CONSTANT_SIMT_BRANCH;
            break;
        case ModeNum::REFLECT:
            tilingKey_ = REFLECT_SIMT_BRANCH;
            break;
        case ModeNum::SYMMETRIC:
            tilingKey_ = SYMMETRIC_SIMT_BRANCH;
            break;
        case ModeNum::EDGE:
            tilingKey_ = EDGE_SIMT_BRANCH;
            break;
        case ModeNum::CIRCULAR:
            tilingKey_ = CIRCULAR_SIMT_BRANCH;
            break;
        default:
            tilingKey_ = CONSTANT_SIMT_BRANCH;
            break;
    }
}

ge::GraphStatus PadV3GradACTiling::DoTiling()
{
    OP_LOGD(context_, "Start PadV3GradACTiling DoTiling.");
    tilingData_ = context_->GetTilingData<PadV3GradACTilingData>();
    OP_CHECK_IF(tilingData_ == nullptr, OP(0) << "get tilingdata ptr failed", return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckParam() == ge::GRAPH_FAILED, OP(0) << "CheckParam failed", return ge::GRAPH_FAILED);
    OP_CHECK_IF(MergeAxis() == ge::GRAPH_FAILED, OP(0) << "MergeAxis failed", return ge::GRAPH_FAILED);
    DoTilingWithSIMT();
    tilingData_->dimNum = dimNum_;
    for (uint8_t i = 0; i < dimNum_; ++i) {
        tilingData_->rightPad[i] = rightPad_[i];
    }
    context_->SetTilingKey(tilingKey_);
    OP_LOGI(
        context_,
        "tilingData is dimNum = %u, inShape: [%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu], outShape: [%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu], \
        inStride: [%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu], outStride: [%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu], leftPad: [%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld], rightPad: [%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld], tilingKey: %lu",
        tilingData_->dimNum,
        tilingData_->inShape[0], tilingData_->inShape[1], tilingData_->inShape[2], tilingData_->inShape[3],
        tilingData_->inShape[4], tilingData_->inShape[5], tilingData_->inShape[6], tilingData_->inShape[7],
        tilingData_->outShape[0], tilingData_->outShape[1], tilingData_->outShape[2], tilingData_->outShape[3],
        tilingData_->outShape[4], tilingData_->outShape[5], tilingData_->outShape[6], tilingData_->outShape[7],
        tilingData_->inStride[0], tilingData_->inStride[1], tilingData_->inStride[2], tilingData_->inStride[3],
        tilingData_->inStride[4], tilingData_->inStride[5], tilingData_->inStride[6], tilingData_->inStride[7],
        tilingData_->outStride[0], tilingData_->outStride[1], tilingData_->outStride[2], tilingData_->outStride[3],
        tilingData_->outStride[4], tilingData_->outStride[5], tilingData_->outStride[6], tilingData_->outStride[7],
        tilingData_->leftPad[0], tilingData_->leftPad[1], tilingData_->leftPad[2], tilingData_->leftPad[3],
        tilingData_->leftPad[4], tilingData_->leftPad[5], tilingData_->leftPad[6], tilingData_->leftPad[7],
        tilingData_->rightPad[0], tilingData_->rightPad[1], tilingData_->rightPad[2], tilingData_->rightPad[3],
        tilingData_->rightPad[4], tilingData_->rightPad[5], tilingData_->rightPad[6], tilingData_->rightPad[7],
        tilingKey_);
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling
