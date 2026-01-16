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
 * \file im2col_tiling_simt_arch35.cpp
 * \brief implemention of Im2ColAsc tiling
 */
#include "im2col_tiling_simt_arch35.h"
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "platform/platform_ascendc.h"
#include "util/platform_util.h"
#include <cstring>

using namespace ge;

namespace optiling {
namespace Im2ColAsc {
static constexpr int64_t SIMT_SIZE = 1024;
static constexpr int64_t HALF_VL_LEN = 128;
static constexpr uint64_t SYS_WORKSPACE_SIZE = static_cast<uint64_t>(16 * 1024 * 1024);
static constexpr size_t ATTR_IDX_KSIZES = 0U;
static constexpr size_t ATTR_IDX_STRIDES = 1U;
static constexpr size_t ATTR_IDX_DILATIONS = 2U;
static constexpr size_t ATTR_IDX_PADDING_MODE = 3U;
static constexpr size_t ATTR_IDX_PADS = 4U;

std::string Im2ColTiling::PrintTilingData()
{
    std::string tdStr;
    if (tilingKey_ == ::Im2ColAsc::TILING_SIMT_NCHW || tilingKey_ == ::Im2ColAsc::TILING_SIMT_NHWC) {
        tdStr += std::to_string(tilingDataSimt_.realCoreNum) + ",";
        tdStr += std::to_string(tilingDataSimt_.blockFactor) + ",";
        tdStr += std::to_string(tilingDataSimt_.blockTailFactor) + ",";
        tdStr += std::to_string(tilingDataSimt_.mainCoreNum) + ",";
        tdStr += std::to_string(tilingDataSimt_.batchSize) + ",";
        tdStr += std::to_string(tilingDataSimt_.channel) + ",";
        tdStr += std::to_string(tilingDataSimt_.height) + ",";
        tdStr += std::to_string(tilingDataSimt_.width) + ",";
        tdStr += std::to_string(tilingDataSimt_.hKSize) + ",";
        tdStr += std::to_string(tilingDataSimt_.wKSize) + ",";
        tdStr += std::to_string(tilingDataSimt_.hDilation) + ",";
        tdStr += std::to_string(tilingDataSimt_.wDilation) + ",";
        tdStr += std::to_string(tilingDataSimt_.hStride) + ",";
        tdStr += std::to_string(tilingDataSimt_.wStride) + ",";
        tdStr += std::to_string(tilingDataSimt_.hPaddingBefore) + ",";
        tdStr += std::to_string(tilingDataSimt_.hPaddingAfter) + ",";
        tdStr += std::to_string(tilingDataSimt_.wPaddingBefore) + ",";
        tdStr += std::to_string(tilingDataSimt_.wPaddingAfter) + ",";
        tdStr += std::to_string(tilingDataSimt_.convHSize) + ",";
        tdStr += std::to_string(tilingDataSimt_.convWSize) + ",";
    }
    return tdStr;
}

template <typename T>
ge::graphStatus Im2ColTiling::SetTilingStruct(T& tilingSturct)
{
    auto ptrTD = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, ptrTD);
    auto capSize = ptrTD->GetCapacity();
    void* ptrData = ptrTD->GetData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, ptrData);
    void* ptrStruct = static_cast<void*>(&tilingSturct);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ptrStruct);
    OP_CHECK_IF(
        memcpy_s(ptrData, capSize, ptrStruct, sizeof(tilingSturct)) != 0,
        OP_LOGE(context_->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    ptrTD->SetDataSize(sizeof(tilingSturct));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::SetTilingData()
{
    switch (tilingKey_) {
        case ::Im2ColAsc::TILING_SIMT_NCHW:
        case ::Im2ColAsc::TILING_SIMT_NHWC:
            OP_CHECK_IF(
                SetTilingStruct<::Im2ColAsc::Im2ColSimtTilingData>(tilingDataSimt_) !=
                    ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "Set simt tiling struct is failed!"), return ge::GRAPH_FAILED);
            break;
        default:
            return ge::GRAPH_SUCCESS;
            break;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::WriteTilingData()
{
    OP_CHECK_IF(
        context_->SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "Set tiling key is failed!"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        context_->SetBlockDim(static_cast<uint32_t>(realCoreNum_)) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "Set used core size is failed!"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        SetTilingData() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "set tiling data failed!"),
        return ge::GRAPH_FAILED);
    size_t totalWorkspaceSize = SYS_WORKSPACE_SIZE;
    size_t* ptrWS = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ptrWS);
    ptrWS[0] = totalWorkspaceSize;

    OP_LOGI(context_->GetNodeName(), "The tiling data is: %s", PrintTilingData().c_str());

    return ge::GRAPH_SUCCESS;
}

void Im2ColTiling::CalcSimtTilingData()
{
    threadNum_ = 1024;

    tilingDataSimt_.batchSize = batchSize_;
    tilingDataSimt_.channel = channel_;
    tilingDataSimt_.height = height_;
    tilingDataSimt_.width = width_;
    tilingDataSimt_.hKSize = hKSize_;
    tilingDataSimt_.wKSize = wKSize_;
    tilingDataSimt_.hDilation = hDilation_;
    tilingDataSimt_.wDilation = wDilation_;
    tilingDataSimt_.hStride = hStride_;
    tilingDataSimt_.wStride = wStride_;
    tilingDataSimt_.hPaddingBefore = hPaddingBefore_;
    tilingDataSimt_.hPaddingAfter = hPaddingAfter_;
    tilingDataSimt_.wPaddingBefore = wPaddingBefore_;
    tilingDataSimt_.wPaddingAfter = wPaddingAfter_;
    tilingDataSimt_.convHSize = convHSize_;
    tilingDataSimt_.convWSize = convWSize_;

    // 分核信息
    uint64_t totalElement = batchSize_* channel_ * hKSize_ * wKSize_ * convHSize_ * convWSize_;
    SetBlockSplitInfo(totalElement); // SIMT只关注element，所以分核简化为一维，和纯搬运一致
    tilingDataSimt_.realCoreNum = realCoreNum_;
    tilingDataSimt_.blockFactor = blockFactor_;
    tilingDataSimt_.blockTailFactor = blockTailFactor_;
    tilingDataSimt_.mainCoreNum = mainCoreNum_;
    tilingDataSimt_.threadNum = threadNum_;

}

// 分核
void Im2ColTiling::SetBlockSplitInfo(uint64_t totalElement)
{
    uint32_t coreNum = compileInfo_->coreNum;
    uint32_t sideLengthFactor = HALF_VL_LEN / xDtypeSize_;
    uint32_t alignEleBlockCount = Ops::Base::CeilDiv(totalElement, static_cast<uint64_t>(sideLengthFactor));
    uint32_t cores = std::min(coreNum, alignEleBlockCount);
    realCoreNum_ = cores;
    blockFactor_ = Ops::Base::CeilDiv(alignEleBlockCount, realCoreNum_) * sideLengthFactor;
    mainCoreNum_ = (alignEleBlockCount % realCoreNum_ == 0) ? realCoreNum_ : (alignEleBlockCount % realCoreNum_);
    blockTailFactor_ = blockFactor_ - sideLengthFactor;
    OP_LOGI(
        context_->GetNodeName(),
        "Get block split alignEleBlockCount:%ld, realCoreNum:%ld, mainCoreNum:%ld, blockFactor:%ld, blockTailFactor:%ld.",
        alignEleBlockCount, realCoreNum_, mainCoreNum_, blockFactor_, blockTailFactor_);
}

void Im2ColTiling::CalcTilingData()
{
    if (xFormat_  == ge::Format::FORMAT_NCHW) {
        tilingKey_ = ::Im2ColAsc::TILING_SIMT_NCHW;
    } else if (xFormat_ == ge::Format::FORMAT_NHWC) {
        tilingKey_ = ::Im2ColAsc::TILING_SIMT_NHWC;
    }
    CalcSimtTilingData();
}

ge::graphStatus Im2ColTiling::CheckInputDim()
{
    int64_t dimNum = inputShape_.GetDimNum();
    OP_CHECK_IF(
        dimNum != 4, OP_LOGE(context_, "input shape dim num should be 4, but got %ld", dimNum), return ge::GRAPH_FAILED);

    batchSize_ = inputShape_.GetDim(0);
    if(xFormat_  == ge::Format::FORMAT_NCHW) {
        channel_ = inputShape_.GetDim(1);
        height_ = inputShape_.GetDim(2);
        width_ = inputShape_.GetDim(3);
    } else if (xFormat_ == ge::Format::FORMAT_NHWC) {
        height_ = inputShape_.GetDim(1);
        width_ = inputShape_.GetDim(2);
        channel_ = inputShape_.GetDim(3);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::CheckKSizes(const gert::RuntimeAttrs* attrs)
{
    auto ksizes = attrs->GetListInt(ATTR_IDX_KSIZES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ksizes);
    auto size = ksizes->GetSize();
    OP_CHECK_IF((size != 2), OP_LOGE(context_, "ksizes size should be 2, but got %lu", size), return ge::GRAPH_FAILED);

    // kernel_size <= 0
    for (size_t i = 0; i < size; ++i) {
        OP_CHECK_IF(
            (ksizes->GetData()[i] <= 0),
            OP_LOGE(context_, "ksizes should > 0, but got %ld at index %lu", ksizes->GetData()[i], i),
            return ge::GRAPH_FAILED);
    }

    hKSize_ = ksizes->GetData()[0];
    wKSize_ = ksizes->GetData()[1];
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::CheckStrides(const gert::RuntimeAttrs* attrs)
{
    auto strides = attrs->GetListInt(ATTR_IDX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, strides);
    auto size = strides->GetSize();
    OP_CHECK_IF(
        (size <= 0 || size > 2), OP_LOGE(context_, "strides size should be 1 or 2, but got %lu", size),
        return ge::GRAPH_FAILED);

    // strides <= 0
    for (size_t i = 0; i < size; ++i) {
        OP_CHECK_IF(
            (strides->GetData()[i] <= 0),
            OP_LOGE(context_, "strides should > 0, but got %ld at index %lu", strides->GetData()[i], i),
            return ge::GRAPH_FAILED);
    }

    hStride_ = strides->GetData()[0];
    wStride_ = strides->GetData()[size == 1 ? 0 : 1];

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::CheckDilations(const gert::RuntimeAttrs* attrs)
{
    auto dilations = attrs->GetListInt(ATTR_IDX_DILATIONS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dilations);
    auto size = dilations->GetSize();
    OP_CHECK_IF(
        (size <= 0 || size > 2), OP_LOGE(context_, "dilations size should be 1 or 2, but got %lu", size),
        return ge::GRAPH_FAILED);

    // dilations <= 0
    for (size_t i = 0; i < size; ++i) {
        OP_CHECK_IF(
            (dilations->GetData()[i] <= 0),
            OP_LOGE(context_, "dilations should > 0, but got %ld at index %lu", dilations->GetData()[i], i),
            return ge::GRAPH_FAILED);
    }

    hDilation_ = dilations->GetData()[0];
    wDilation_ = dilations->GetData()[size == 1 ? 0 : 1];

    return ge::GRAPH_SUCCESS;
}

 void Im2ColTiling::CalcNeedPadding()
{
    auto effectH = (hKSize_ - 1) * hDilation_ + 1;
    auto effectW = (wKSize_ - 1) * wDilation_ + 1;
    int64_t outputHSize = Ops::Base::CeilDiv(height_, hStride_);
    int64_t outputWSize = Ops::Base::CeilDiv(width_, wStride_);
    int64_t hNeedPadding = std::max(0L, (outputHSize - 1) * hStride_ + effectH - height_);
    int64_t wNeedPadding = std::max(0L, (outputWSize - 1) * wStride_ + effectW - width_);

    hPaddingBefore_ = hNeedPadding / 2;
    hPaddingAfter_ = hNeedPadding - hPaddingBefore_;
    wPaddingBefore_ = wNeedPadding / 2;
    wPaddingAfter_ = wNeedPadding - wPaddingBefore_;
}


ge::graphStatus Im2ColTiling::CheckPadding(const gert::RuntimeAttrs* attrs)
{
    auto paddingMode = attrs->GetStr(ATTR_IDX_PADDING_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingMode);
    std::string_view mode = std::string_view(paddingMode);
    
    if (mode == "CALCULATED") {
        auto pads = attrs->GetListInt(ATTR_IDX_PADS);
        OP_CHECK_NULL_WITH_CONTEXT(context_, pads);
        auto size = pads->GetSize();
        for (size_t i = 0; i < size; ++i) {
            OP_CHECK_IF(
                (pads->GetData()[i] < 0),
                OP_LOGE(context_, "pads should >= 0, but got %ld at index %lu", pads->GetData()[i], i),
                return ge::GRAPH_FAILED);
        }
        if (size == 1) {
            hPaddingBefore_ = pads->GetData()[0];
            hPaddingAfter_ = pads->GetData()[0];
            wPaddingBefore_ = pads->GetData()[0];
            wPaddingAfter_ = pads->GetData()[0];
        } else if(size == 2) {
            hPaddingBefore_ = pads->GetData()[0];
            hPaddingAfter_ = pads->GetData()[0];
            wPaddingBefore_ = pads->GetData()[1];
            wPaddingAfter_ = pads->GetData()[1];
        } else if(size == 4) {
            hPaddingBefore_ = pads->GetData()[0];
            hPaddingAfter_ = pads->GetData()[1];
            wPaddingBefore_ = pads->GetData()[2];
            wPaddingAfter_ = pads->GetData()[3];
        } else {
            OP_LOGE(context_, "pads size should be 1, 2, or 4, but got %lu", size);
            return ge::GRAPH_FAILED;
        }
        convHSize_ = (height_ + hPaddingBefore_ + hPaddingAfter_ - (hKSize_ - 1)* hDilation_ - 1) / hStride_ + 1;
        convWSize_ = (width_ + wPaddingBefore_ + wPaddingAfter_ - (wKSize_ - 1) * wDilation_ - 1) / wStride_ + 1;
        return ge::GRAPH_SUCCESS;
    }
    if (mode == "VALID") {
        hPaddingBefore_ = 0;
        hPaddingAfter_ = 0;
        wPaddingBefore_ = 0;
        wPaddingAfter_ = 0;
        convHSize_ = (height_ + hPaddingBefore_ + hPaddingAfter_ - (hKSize_ - 1)* hDilation_ - 1) / hStride_ + 1;
        convWSize_ = (width_ + wPaddingBefore_ + wPaddingAfter_ - (wKSize_ - 1) * wDilation_ - 1) / wStride_ + 1;
        return ge::GRAPH_SUCCESS;
    }
    if (mode == "SAME") {
        CalcNeedPadding();
        convHSize_ = (height_ + hPaddingBefore_ + hPaddingAfter_ - (hKSize_ - 1)* hDilation_ - 1) / hStride_ + 1;
        convWSize_ = (width_ + wPaddingBefore_ + wPaddingAfter_ - (wKSize_ - 1) * wDilation_ - 1) / wStride_ + 1;
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGE(context_, "padding_mode should be \"CALCULATED\", \"SAME\", or \"VALID\", but got %s", paddingMode);
    return ge::GRAPH_FAILED;
}

ge::graphStatus Im2ColTiling::CheckParam()
{
    // 校验输入shape
    auto xInput = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInput);
    auto xInputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputDesc);
    ge::DataType xDtype = xInputDesc->GetDataType();
    xDtypeSize_ = ge::GetSizeByDataType(xDtype);
    const gert::Shape& xInputShape = xInput->GetStorageShape();
    OP_CHECK_IF(
        xInputShape.GetDimNum() == 0, OP_LOGE(context_->GetNodeName(), "The input is scalar."),
        return ge::GRAPH_FAILED);
    inputShape_ = xInputShape;
    xFormat_ = xInputDesc->GetStorageFormat();

    // 校验获取N, C, H, W
    auto ret = CheckInputDim();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "Param check failed"), return ge::GRAPH_FAILED);

    // 校验获取属性
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    ret = CheckKSizes(attrs);
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "Param check failed"), return ge::GRAPH_FAILED);
    ret = CheckStrides(attrs);
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "Param check failed"), return ge::GRAPH_FAILED);
    ret = CheckDilations(attrs);
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "Param check failed"), return ge::GRAPH_FAILED);
    ret = CheckPadding(attrs);
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "Param check failed"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (hDilation_ * hKSize_ - 1 > height_ + hPaddingBefore_ + hPaddingAfter_) || (wDilation_ * wKSize_ - 1 > width_ + wPaddingBefore_ + wPaddingAfter_),
        OP_LOGE(context_, "dilation * kernelSize should be less than input shape + padding."),
        return ge::GRAPH_FAILED;
    );
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::DoTiling()
{
    compileInfo_ = reinterpret_cast<const Im2ColCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo_);

    OP_CHECK_IF(
        CheckParam() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "Do tiling is failed!"),
        return ge::GRAPH_FAILED);
    CalcTilingData();
    return WriteTilingData();
}
} // namespace Im2ColAsc

static ge::graphStatus Tiling4Im2Col(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("Tiling4Im2Col", "The context is nullptr!"), return ge::GRAPH_FAILED);

    Im2ColAsc::Im2ColTiling op(context);
    return op.DoTiling();
}

static ge::graphStatus TilingPrepare4Im2ColAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Enter TilingPrepare4Im2ColAscendC.");

    auto compileInfo = context->GetCompiledInfo<Im2ColAsc::Im2ColCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->coreNum < 1),
        OP_LOGE(context->GetNodeName(), "The core num is invalid, %u.", compileInfo->coreNum), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<uint32_t>(ubSize);
    OP_CHECK_IF(
        (compileInfo->ubSize < 1), OP_LOGE(context->GetNodeName(), "The ub size is invalid, %u.", compileInfo->ubSize),
        return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "Exit TilingPrepare4Im2ColAscendC.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4Im2Col(gert::TilingParseContext* context)
{
    OP_CHECK_IF(
        context == nullptr, OP_LOGE("TilingPrepare4Im2Col", "The context is nullptr!"), return ge::GRAPH_FAILED);
    auto compileInfo = context->GetCompiledInfo<Im2ColAsc::Im2ColCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    compileInfo->isAscendC = Ops::Math::OpTiling::IsRegbaseSocVersion(context);
    if (compileInfo->isAscendC) {
        return TilingPrepare4Im2ColAscendC(context);
    }
    OP_LOGE("TilingPrepare4Im2Col", "AscendC TilingPrepare4Im2Col is failed.");
    return ge::GRAPH_FAILED;
}


// register tiling interface of the Im2ColAsc op.
IMPL_OP_OPTILING(Im2col)
    .Tiling(Tiling4Im2Col)
    .TilingParse<Im2ColAsc::Im2ColCompileInfo>(TilingPrepare4Im2Col);
} // namespace optiling