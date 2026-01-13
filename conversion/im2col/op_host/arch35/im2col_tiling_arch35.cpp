/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "conversion/im2col/op_kernel/arch35/im2col_tilingdata.h"
#include "conversion/im2col/op_kernel/arch35/im2col_tilingkey.h"
#include "platform/platform_ascendc.h"
#include "util/platform_util.h"
#include "util/math_util.h"
#include "exe_graph/runtime/runtime_attrs.h"

namespace optiling {
// NCHW格式维度索引
static constexpr size_t NCHW_N_DIM = 0U;
static constexpr size_t NCHW_C_DIM = 1U;
static constexpr size_t NCHW_H_DIM = 2U;
static constexpr size_t NCHW_W_DIM = 3U;
// NHWC格式维度索引
static constexpr size_t NHWC_N_DIM = 0U;
static constexpr size_t NHWC_H_DIM = 1U;
static constexpr size_t NHWC_W_DIM = 2U;
static constexpr size_t NHWC_C_DIM = 3U;
// 属性索引
static constexpr size_t ATTR_IDX_KSIZES = 0U;
static constexpr size_t ATTR_IDX_STRIDES = 1U;
static constexpr size_t ATTR_IDX_DILATIONS = 2U;
static constexpr size_t ATTR_IDX_PADDING_MODE = 3U;
static constexpr size_t ATTR_IDX_PADS = 4U;

// NCHW 常量

// NHWC 常量

// SIMT 常量

class Im2ColTiling {
private:
    /* data */
    // soc info
    uint64_t ubSize_{0};
    uint64_t ubBlockSize_{0};
    uint32_t coreNum_{0};
    uint64_t cacheLineSize_{0};
    int32_t ubBlockElements_{0};
    int32_t cacheLineElements_{0};

    // tiling key param
    ge::Format inputFormat_;
    bool isSIMT_{false};
    bool isPadding_{false};
    uint64_t ubAxis_{0};

    // 输入参数
    int32_t dSize_{0};
    Im2ColInputInfo input_;

    // 中间计算结果
    // 卷积核影响HW
    int64_t effectH_{0};
    int64_t effectW_{0};
    // 填充后的HW
    int64_t paddedH_{0};
    int64_t paddedW_{0};
    // Lw，每个输入W上的核数
    int64_t convKernelNumInWidth_{1};
    // Lh，每个输入H上的核数
    int64_t convKernelNumInHeight_{1};
    // 总核数 = Lw * Lh = L = Ow
    int64_t convKernelNum_{1};
    // 核大小 = kw * kh = Oh
    int64_t convKernelSize_{1};
    // 实际核数
    uint32_t realCoreNum_{0};

    // tiling context
    gert::TilingContext* context_;

public:
    explicit Im2ColTiling(gert::TilingContext* context) : context_(context) {};
    ~Im2ColTiling();

    ge::graphStatus DoTiling();

private:
    // 参数检查，数据获取
    ge::graphStatus ParamCheck();
    ge::graphStatus CheckKSizes(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckStrides(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckDilations(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckPadding(const gert::RuntimeAttrs* attrs);
    ge::graphStatus CheckCalcuatedPadding(const gert::RuntimeAttrs* attrs);
    void InferOut();
    ge::graphStatus GetSocInfo();

    // tiling 计算
    ge::graphStatus Tiling4Format();
    ge::graphStatus Tiling4NCHW();
    ge::graphStatus Tiling4NHWC();
    ge::graphStatus Tiling4SIMT();

    // 辅助函数
    template <typename T>
    inline T AlignBlock(T elementCount);
    // NCHW
    // NHWC
    // SIMT

    // 打印
    void ShowBaseTilingData();
    void ShowNCHWTilingData();
    void ShowNHWCTilingData();
    void ShowSIMTTilingData();
};

Im2ColTiling::~Im2ColTiling()
{}

ge::graphStatus Im2ColTiling::DoTiling()
{
    // 校验属性
    auto ret = ParamCheck();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    // 输出宽高推导
    InferOut();

    // soc信息获取
    ret = GetSocInfo();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    ret = Tiling4Format();
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "DoTiling failed"), return ge::GRAPH_FAILED);

    const uint64_t tilingKey = GET_TPL_TILING_KEY(inputFormat_, isSIMT_, isPadding_, ubAxis_);
    OP_LOGI(
        context_->GetNodeName(), "tilingKey is %lu, inputFormat %d, isSIMT %d, isPadding %d, ubAxis %d", tilingKey,
        inputFormat_, isSIMT_, isPadding_, ubAxis_);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(realCoreNum_);
    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

template <typename T>
inline T Im2ColTiling::AlignBlock(T elementCount)
{
    return Ops::Base::CeilAlign(elementCount, static_cast<T>(ubBlockElements_));
}

void Im2ColTiling::ShowBaseTilingData()
{
    OP_LOGI(
        context_,
        "input: N %ld, C %ld, H %ld, W %ld,"
        " kernel (%ld, %ld), stride (%ld, %ld), dilation (%ld, %ld), pad (%ld, %ld, %ld, %ld)",
        input_.N, input_.C, input_.H, input_.W, input_.hKernelSize, input_.wKernelSize, input_.hStride, input_.wStride,
        input_.hDilation, input_.wDilation, input_.hPaddingBefore, input_.hPaddingAfter, input_.wPaddingBefore,
        input_.wPaddingAfter);
    // soc 信息
    OP_LOGI(
        context_, "soc info: ubSize %lu, coreNum %u, cacheLineSize %lu, ubBlockSize %lu ", ubSize_, coreNum_,
        cacheLineSize_, ubBlockSize_);
    // 中间计算结果
    OP_LOGI(
        context_,
        "middle data: convKernelNumInWidth %ld, convKernelNumInHeight %ld, convKernelNum %ld, convKernelSize %ld",
        convKernelNumInWidth_, convKernelNumInHeight_, convKernelNum_, convKernelSize_);
}

void Im2ColTiling::ShowNCHWTilingData()
{
    ShowBaseTilingData();
    auto tilingData = context_->GetTilingData<Im2ColNCHWTilingData>();
    OP_LOGI(
        context_,
        "tiling data: ubFactorH %d, ubFactorW %d, ubFactorNC %d, w4ubFactorW % d,"
        " lines4ubFactorW % d, lines4ubFactorH % d",
        tilingData->ubFactorH, tilingData->ubFactorW, tilingData->ubFactorNC, tilingData->w4ubFactorW,
        tilingData->lines4ubFactorW, tilingData->lines4ubFactorH);
    OP_LOGI(
        context_, "\t: convKernelNumInWidth %ld, convKernelNumInHeight %ld", tilingData->convKernelNumInWidth,
        tilingData->convKernelNumInHeight);
    OP_LOGI(
        context_, "\t: totalRectAngles %ld, rectAnglesPerCore %d, outHWrectAngles %d", tilingData->totalRectAngles,
        tilingData->rectAnglesPerCore, tilingData->outHWrectAngles);
    OP_LOGI(
        context_, "\t: inputBufferSize %d, outputBufferSize %d", tilingData->inputBufferSize,
        tilingData->outputBufferSize);
}

void Im2ColTiling::ShowNHWCTilingData()
{
    ShowBaseTilingData();
}

void Im2ColTiling::ShowSIMTTilingData()
{
    ShowBaseTilingData();
}

static ge::graphStatus GetImgDataDims(
    gert::TilingContext* context, const gert::Shape& shape, const ge::Format& format, Im2ColInputInfo& inputInfo)
{
    int64_t dimNum = shape.GetDimNum();
    OP_CHECK_IF(
        dimNum != 4, OP_LOGE(context, "input shape dim num should be 4, but got %ld", dimNum), return ge::GRAPH_FAILED);

    if (format == ge::Format::FORMAT_NCHW) {
        inputInfo.N = shape.GetDim(NCHW_N_DIM);
        inputInfo.C = shape.GetDim(NCHW_C_DIM);
        inputInfo.H = shape.GetDim(NCHW_H_DIM);
        inputInfo.W = shape.GetDim(NCHW_W_DIM);
        return ge::GRAPH_SUCCESS;
    }
    if (format == ge::Format::FORMAT_NHWC) {
        inputInfo.N = shape.GetDim(NHWC_N_DIM);
        inputInfo.H = shape.GetDim(NHWC_H_DIM);
        inputInfo.W = shape.GetDim(NHWC_W_DIM);
        inputInfo.C = shape.GetDim(NHWC_C_DIM);
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGE(context, "unsupport format %d", format);
    return ge::GRAPH_FAILED;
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

    input_.hKernelSize = ksizes->GetData()[0];
    input_.wKernelSize = ksizes->GetData()[1];
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::CheckStrides(const gert::RuntimeAttrs* attrs)
{
    auto strides = attrs->GetListInt(ATTR_IDX_STRIDES);
    OP_CHECK_NULL_WITH_CONTEXT(context_, strides);
    auto size = strides->GetSize();
    OP_CHECK_IF(
        (size < 1 || size > 2), OP_LOGE(context_, "strides size should be 1 or 2, but got %lu", size),
        return ge::GRAPH_FAILED);

    // strides <= 0
    for (size_t i = 0; i < size; ++i) {
        OP_CHECK_IF(
            (strides->GetData()[i] <= 0),
            OP_LOGE(context_, "strides should > 0, but got %ld at index %lu", strides->GetData()[i], i),
            return ge::GRAPH_FAILED);
    }

    input_.hStride = strides->GetData()[0];
    input_.wStride = strides->GetData()[size == 1 ? 0 : 1];

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::CheckDilations(const gert::RuntimeAttrs* attrs)
{
    auto dilations = attrs->GetListInt(ATTR_IDX_DILATIONS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dilations);
    auto size = dilations->GetSize();
    OP_CHECK_IF(
        (size < 1 || size > 2), OP_LOGE(context_, "dilations size should be 1 or 2, but got %lu", size),
        return ge::GRAPH_FAILED);

    // dilations <= 0
    for (size_t i = 0; i < size; ++i) {
        OP_CHECK_IF(
            (dilations->GetData()[i] <= 0),
            OP_LOGE(context_, "dilations should > 0, but got %ld at index %lu", dilations->GetData()[i], i),
            return ge::GRAPH_FAILED);
    }

    input_.hDilation = dilations->GetData()[0];
    input_.wDilation = dilations->GetData()[size == 1 ? 0 : 1];

    // 相对于KernelSize，受影响的宽、高
    effectH_ = (input_.hKernelSize - 1) * input_.hDilation + 1;
    effectW_ = (input_.wKernelSize - 1) * input_.wDilation + 1;
    return ge::GRAPH_SUCCESS;
}

static int64_t CalcNeedPadding(
    const int64_t inputSize, const int64_t effectSize, const int64_t stride, int64_t& paddingBefore,
    int64_t& paddingAfter)
{
    int64_t outputSize = Ops::Base::CeilDiv(inputSize, stride);
    int64_t needPadding = std::max(0L, (outputSize - 1) * stride + effectSize - inputSize);
    paddingBefore = needPadding / 2;
    paddingAfter = needPadding - paddingBefore;
    return outputSize;
}

ge::graphStatus Im2ColTiling::CheckCalcuatedPadding(const gert::RuntimeAttrs* attrs)
{
    auto pads = attrs->GetListInt(ATTR_IDX_PADS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, pads);
    auto size = pads->GetSize();
    // pads <= 0
    for (size_t i = 0; i < size; ++i) {
        OP_CHECK_IF(
            (pads->GetData()[i] < 0),
            OP_LOGE(context_, "pads should >= 0, but got %ld at index %lu", pads->GetData()[i], i),
            return ge::GRAPH_FAILED);
    }
    if (size == 1U) {
        input_.hPaddingBefore = pads->GetData()[0];
        input_.hPaddingAfter = pads->GetData()[0];
        input_.wPaddingBefore = pads->GetData()[0];
        input_.wPaddingAfter = pads->GetData()[0];
        return ge::GRAPH_SUCCESS;
    }
    if (size == 2U) {
        input_.hPaddingBefore = pads->GetData()[0];
        input_.hPaddingAfter = pads->GetData()[0];
        input_.wPaddingBefore = pads->GetData()[1];
        input_.wPaddingAfter = pads->GetData()[1];
        return ge::GRAPH_SUCCESS;
    }
    if (size == 4U) {
        input_.hPaddingBefore = pads->GetData()[0];
        input_.hPaddingAfter = pads->GetData()[1];
        input_.wPaddingBefore = pads->GetData()[2];
        input_.wPaddingAfter = pads->GetData()[3];
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGE(context_, "pads size should be 1, 2, or 4, but got %lu", size);
    return ge::GRAPH_FAILED;
}

ge::graphStatus Im2ColTiling::CheckPadding(const gert::RuntimeAttrs* attrs)
{
    auto paddingMode = attrs->GetStr(ATTR_IDX_PADDING_MODE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingMode);
    std::string_view mode = std::string_view(paddingMode);

    if (mode == "CALCULATED") {
        return CheckCalcuatedPadding(attrs);
    }
    if (mode == "VALID") {
        input_.hPaddingBefore = 0;
        input_.hPaddingAfter = 0;
        input_.wPaddingBefore = 0;
        input_.wPaddingAfter = 0;
        return ge::GRAPH_SUCCESS;
    }
    if (mode == "SAME") {
        CalcNeedPadding(input_.H, effectH_, input_.hStride, input_.hPaddingBefore, input_.hPaddingAfter);
        CalcNeedPadding(input_.W, effectW_, input_.wStride, input_.wPaddingBefore, input_.wPaddingAfter);
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGE(context_, "padding_mode should be \"CALCULATED\", \"SAME\", or \"VALID\", but got %s", paddingMode);
    return ge::GRAPH_FAILED;
}

ge::graphStatus Im2ColTiling::ParamCheck()
{
    auto inputValueDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputValueDesc);

    auto inputDataType = inputValueDesc->GetDataType();
    dSize_ = ge::GetSizeByDataType(inputDataType);
    OP_CHECK_IF(dSize_ <= 0, OP_LOGE(context_, "data size should be positive"), return ge::GRAPH_FAILED);

    // 校验输入shape
    auto inputShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputShape);

    // 获取 N/C/H/W
    auto storageShape = inputShape->GetStorageShape();
    inputFormat_ = inputValueDesc->GetStorageFormat();
    auto ret = GetImgDataDims(context_, storageShape, inputFormat_, input_);
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(context_, "Param check failed"), return ge::GRAPH_FAILED);

    // 校验属性值是否合法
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
    isPadding_ =
        input_.hPaddingBefore > 0 || input_.hPaddingAfter > 0 || input_.wPaddingBefore > 0 || input_.wPaddingAfter > 0;

    // padding 后的HW
    paddedH_ = input_.H + input_.hPaddingBefore + input_.hPaddingAfter;
    paddedW_ = input_.W + input_.wPaddingBefore + input_.wPaddingAfter;

    // 校验 dilation * kernelsize 与输入 shape + padding 关系
    OP_CHECK_IF(
        (effectH_ > paddedH_ || effectW_ > paddedW_),
        OP_LOGE(
            context_, "dilation * kernelsize (%ld, %ld) should be less than input shape + padding (%ld, %ld)", effectH_,
            effectW_, paddedH_, paddedW_),
        return ge::GRAPH_FAILED);
    OP_LOGI(context_, "effect HW is (%ld, %ld), padded HW is (%ld, %ld)", effectH_, effectW_, paddedH_, paddedW_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::Tiling4NCHW()
{
    // 计算tiling data
    auto tilingData = context_->GetTilingData<Im2ColNCHWTilingData>();
    tilingData->input = input_;
    tilingData->convKernelNumInWidth = convKernelNumInWidth_;
    tilingData->convKernelNumInHeight = convKernelNumInHeight_;

    // 打印
    ShowNCHWTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::Tiling4NHWC()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::Tiling4SIMT()
{
    // 设置 tiling key 参数
    isSIMT_ = true;
    // 未使用 tiling key 参数置为默认值
    isPadding_ = false;
    ubAxis_ = 0;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Im2ColTiling::Tiling4Format()
{
    cacheLineElements_ = cacheLineSize_ / dSize_;
    ubBlockElements_ = ubBlockSize_ / dSize_;

    if (inputFormat_ == ge::FORMAT_NCHW) {
        return Tiling4NCHW();
    }
    if (inputFormat_ == ge::FORMAT_NHWC) {
        return Tiling4NHWC();
    }
    OP_LOGE(context_, "unsupport format %d", inputFormat_);
    return ge::GRAPH_FAILED;
}

ge::graphStatus Im2ColTiling::GetSocInfo()
{
    // 获取soc信息, 如ub大小, core数等
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    realCoreNum_ = coreNum_;
    OP_CHECK_IF((coreNum_ == 0U), OP_LOGE(context_, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    OP_CHECK_IF((ubSize_ == 0U), OP_LOGE(context_, "ubSize is 0"), return ge::GRAPH_FAILED);
    cacheLineSize_ = Ops::Base::GetCacheLineSize(context_);
    OP_CHECK_IF((cacheLineSize_ == 0U), OP_LOGE(context_, "Failed to get cache line size."), return ge::GRAPH_FAILED);
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF((ubBlockSize_ == 0U), OP_LOGE(context_, "Failed to get ub block size."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void Im2ColTiling::InferOut()
{
    convKernelNumInWidth_ = (paddedW_ - effectW_) / input_.wStride + 1;
    convKernelNumInHeight_ = (paddedH_ - effectH_) / input_.hStride + 1;
    convKernelNum_ = convKernelNumInWidth_ * convKernelNumInHeight_; // 输出W
    convKernelSize_ = input_.wKernelSize * input_.hKernelSize;       // 输出H
}

static ge::graphStatus Tiling4Im2Col(gert::TilingContext* context)
{
    // DoTiling
    Im2ColTiling tiling{context};
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForIm2Col([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Im2col).Tiling(Tiling4Im2Col).TilingParse<Im2ColCompileInfo>(TilingPrepareForIm2Col);
} // namespace optiling
