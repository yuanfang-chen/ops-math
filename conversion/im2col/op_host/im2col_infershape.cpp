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
 * \file im2col_infershape.cpp
 * \brief
 */
#include <cmath>
#include <climits>
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
using namespace std;
namespace ops {
// proto input
static constexpr size_t X_IDX = 0;
// proto output
static constexpr size_t Y_IDX = 0;
// proto attributes
static constexpr size_t ATTR_IDX_KSIZE = 0;
static constexpr size_t ATTR_IDX_STRIDES = 1;
static constexpr size_t ATTR_IDX_DILATIONS = 2;
static constexpr size_t ATTR_IDX_PADDING_MODE = 3;
static constexpr size_t ATTR_IDX_PADS = 4;
// support information
static constexpr size_t SUPPORTED_DIM_NUM = 4;

static void InferHWDynamic(
    int64_t in_hw, const string& padding, int64_t effective_filter, int64_t stride, int64_t& out_hw)
{
    if (in_hw == -1) {
        out_hw = -1;
    } else {
        if (padding == "VALID") {
            out_hw = (stride > 1) ? (in_hw - effective_filter + stride) / stride : (in_hw - effective_filter + 1);
        } else if (padding == "SAME") {
            out_hw = (stride > 1) ? (in_hw + stride - 1) / stride : in_hw;
        }
    }
}

static graphStatus InferShape4Im2col(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "Im2col infershape funtion start!");
    // Get input desc
    const gert::CompileTimeTensorDesc* tensorDescIn = context->GetInputDesc(X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tensorDescIn);

    // Get output desc
    const gert::CompileTimeTensorDesc* tensorDescOutput = context->GetOutputDesc(Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, tensorDescOutput);

    // Define runtime attrs
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context->GetNodeName(), "Get attrs failed."), return ge::GRAPH_FAILED);

    // Get attr ksizes
    const gert::ContinuousVector* ksizePtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_IDX_KSIZE);
    OP_CHECK_IF(ksizePtr == nullptr, OP_LOGE(context->GetNodeName(), "Get ksizes failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ksizePtr->GetSize() != 2,
        OP_LOGE(context->GetNodeName(), "The size of ksizes must be 2 when x_format only support NHWC, NCHW."),
        return ge::GRAPH_FAILED);
    const int64_t* ksizeArray = reinterpret_cast<const int64_t*>(ksizePtr->GetData());
    OP_CHECK_IF(ksizeArray == nullptr, OP_LOGE(context->GetNodeName(), "ksizes is null"), return ge::GRAPH_FAILED);

    // Get attr strides
    const gert::ContinuousVector* stridesPtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_IDX_STRIDES);
    OP_CHECK_IF(stridesPtr == nullptr, OP_LOGE(context->GetNodeName(), "Get strides failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        stridesPtr->GetSize() != 2 && stridesPtr->GetSize() != 1,
        OP_LOGE(context->GetNodeName(), "The size of strides must be 1 or 2 when x_format only support NHWC, NCHW."),
        return ge::GRAPH_FAILED);
    const int64_t* stridesArray = reinterpret_cast<const int64_t*>(stridesPtr->GetData());
    OP_CHECK_IF(stridesArray == nullptr, OP_LOGE(context->GetNodeName(), "strides is null"), return ge::GRAPH_FAILED);

    // Get attr dilations
    const gert::ContinuousVector* dilationsPtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_IDX_DILATIONS);
    OP_CHECK_IF(
        dilationsPtr == nullptr, OP_LOGE(context->GetNodeName(), "Get dilations failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dilationsPtr->GetSize() != 2 && dilationsPtr->GetSize() != 1,
        OP_LOGE(context->GetNodeName(), "The size of dilations must be 1 or 2 when x_format only support NHWC, NCHW."),
        return ge::GRAPH_FAILED);

    const int64_t* dilationsArray = reinterpret_cast<const int64_t*>(dilationsPtr->GetData());
    OP_CHECK_IF(
        dilationsArray == nullptr, OP_LOGE(context->GetNodeName(), "dilations is null"), return ge::GRAPH_FAILED);

    // Get attr padding_mode
    const char* paddingModePtr = attrs->GetAttrPointer<char>(ATTR_IDX_PADDING_MODE);
    OP_CHECK_IF(
        paddingModePtr == nullptr, OP_LOGE(context->GetNodeName(), "Get padding_mode failed."),
        return ge::GRAPH_FAILED);
    string paddingMode = paddingModePtr;
    OP_CHECK_IF(
        paddingMode != "VALID" && paddingMode != "SAME" && paddingMode != "CALCULATED",
        OP_LOGE(context->GetNodeName(), "The padding_mode only support VALID, SAME and CALCULATED."),
        return ge::GRAPH_FAILED);

    // Get attr pads
    const gert::ContinuousVector* padsPtr = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_IDX_PADS);
    OP_CHECK_IF(padsPtr == nullptr, OP_LOGE(context->GetNodeName(), "Get pads failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        padsPtr->GetSize() != 1 && padsPtr->GetSize() != 2 && padsPtr->GetSize() != 4,
        OP_LOGE(context->GetNodeName(), "The size of pads must be 1, 2 or 4 when x_format only support NHWC, NCHW."),
        return ge::GRAPH_FAILED);
    const int64_t* padsArray = reinterpret_cast<const int64_t*>(padsPtr->GetData());
    OP_CHECK_IF(padsArray == nullptr, OP_LOGE(context->GetNodeName(), "pads is null"), return ge::GRAPH_FAILED);

    // Get input format
    const Format dataFormat = tensorDescIn->GetOriginFormat();

    // Get input shape
    const gert::Shape* shapeIn = context->GetInputShape(X_IDX);

    std::map<char, int> idx_map{{'N', 0}, {'H', 1}, {'W', 2}, {'C', 3}};
    if (dataFormat == FORMAT_NCHW) {
        idx_map = {{'N', 0}, {'C', 1}, {'H', 2}, {'W', 3}};
    }
    int64_t in_n = shapeIn->GetDim(idx_map['N']);
    int64_t in_h = shapeIn->GetDim(idx_map['H']);
    int64_t in_w = shapeIn->GetDim(idx_map['W']);
    int64_t in_c = shapeIn->GetDim(idx_map['C']);

    int64_t filter_h = ksizeArray[0];
    int64_t filter_w = ksizeArray[1];
    int64_t stride_h = stridesArray[0];
    int64_t stride_w = stridesArray[0];
    if (stridesPtr->GetSize() == 2) {
        stride_w = stridesArray[1];
    }
    OP_CHECK_IF(
        stride_h == 0 || stride_w == 0, OP_LOGE(context->GetNodeName(), "The stride_h or stride_w should not 0"),
        return ge::GRAPH_FAILED);
    int64_t dilation_h = dilationsArray[0];
    int64_t dilation_w = dilationsArray[0];
    if (dilationsPtr->GetSize() == 2) {
        dilation_w = dilationsArray[1];
    }

    int64_t effective_filter_h = (filter_h - 1) * dilation_h + 1;
    int64_t effective_filter_w = (filter_w - 1) * dilation_w + 1;
    int64_t out_h{0};
    int64_t out_w{0};
    int64_t out_c{0};

    if (paddingMode == "CALCULATED") {
        int64_t pad_h_top;
        int64_t pad_h_bottom;
        int64_t pad_w_before;
        int64_t pad_w_after;
        if (padsPtr->GetSize() == 1) {
            pad_h_top = padsArray[0];
            pad_h_bottom = padsArray[0];
            pad_w_before = padsArray[0];
            pad_w_after = padsArray[0];
        } else if (padsPtr->GetSize() == 2) {
            pad_h_top = padsArray[0];
            pad_h_bottom = padsArray[0];
            pad_w_before = padsArray[1];
            pad_w_after = padsArray[1];
        } else {
            pad_h_top = padsArray[0];
            pad_h_bottom = padsArray[1];
            pad_w_before = padsArray[2];
            pad_w_after = padsArray[3];
        }
        out_h = (in_h == -1) ? -1 : (in_h + pad_h_top + pad_h_bottom - effective_filter_h) / stride_h + 1;
        out_w = (in_w == -1) ? -1 : (in_w + pad_w_before + pad_w_after - effective_filter_w) / stride_w + 1;
    } else {
        InferHWDynamic(in_h, paddingModePtr, effective_filter_h, stride_h, out_h);
        InferHWDynamic(in_w, paddingModePtr, effective_filter_w, stride_w, out_w);
    }

    out_c = (in_c == -1) ? -1 : in_c * filter_h * filter_w;
    auto shapeOut = context->GetOutputShape(Y_IDX);
    shapeOut->SetDimNum(SUPPORTED_DIM_NUM);
    shapeOut->SetDim(idx_map['N'], in_n);
    shapeOut->SetDim(idx_map['C'], out_c);
    shapeOut->SetDim(idx_map['H'], out_h);
    shapeOut->SetDim(idx_map['W'], out_w);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Im2col).InferShape(InferShape4Im2col);
} // namespace ops
