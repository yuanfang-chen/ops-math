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
 * \file reduce_log_sum_exp_infershape.cpp
 * \brief infer shape and infer data type for reduce_log_sum_exp
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr uint32_t kReduceLogSumExpMaxRank = 16U;

template <typename T>
static bool NormalizeAxesFromTensor(const gert::Tensor* axesTensor, int64_t rank, std::vector<int64_t>& normalizedAxes)
{
    normalizedAxes.clear();
    if (axesTensor == nullptr || rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank)) {
        return false;
    }

    const int64_t axesNum = axesTensor->GetShapeSize();
    if (axesNum < 0) {
        return false;
    }
    if (axesNum == 0) {
        normalizedAxes.reserve(static_cast<size_t>(rank));
        for (int64_t axis = 0; axis < rank; ++axis) {
            normalizedAxes.push_back(axis);
        }
        return true;
    }

    const T* axesData = axesTensor->GetData<T>();
    if (axesData == nullptr) {
        return false;
    }

    std::vector<uint8_t> seen(static_cast<size_t>(rank), 0U);
    normalizedAxes.reserve(static_cast<size_t>(axesNum));
    for (int64_t i = 0; i < axesNum; ++i) {
        int64_t axis = static_cast<int64_t>(axesData[i]);
        if (axis < 0) {
            axis += rank;
        }
        if (axis < 0 || axis >= rank) {
            return false;
        }
        if (seen[static_cast<size_t>(axis)] != 0U) {
            continue;
        }
        seen[static_cast<size_t>(axis)] = 1U;
        normalizedAxes.push_back(axis);
    }
    std::sort(normalizedAxes.begin(), normalizedAxes.end());
    return true;
}

static bool GetNormalizedAxes(const gert::Tensor* axesTensor, int64_t rank, std::vector<int64_t>& normalizedAxes)
{
    if (axesTensor == nullptr) {
        return false;
    }
    switch (axesTensor->GetDataType()) {
        case ge::DT_INT32:
            return NormalizeAxesFromTensor<int32_t>(axesTensor, rank, normalizedAxes);
        case ge::DT_INT64:
            return NormalizeAxesFromTensor<int64_t>(axesTensor, rank, normalizedAxes);
        default:
            return false;
    }
}

static bool GetKeepDimsAttr(const gert::RuntimeAttrs* attrs, bool defaultValue = false)
{
    if (attrs == nullptr) {
        return defaultValue;
    }
    const bool* keepDims = attrs->GetBool(0);
    if (keepDims == nullptr) {
        return defaultValue;
    }
    return *keepDims;
}

static ge::graphStatus InferShape4ReduceLogSumExp(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesTensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const int64_t rank = static_cast<int64_t>(xShape->GetDimNum());
    OP_CHECK_IF(rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank),
                OP_LOGE(context->GetNodeName(), "rank %ld is invalid", rank), return ge::GRAPH_PARAM_INVALID);

    std::vector<int64_t> normalizedAxes;
    OP_CHECK_IF(!GetNormalizedAxes(axesTensor, rank, normalizedAxes),
                OP_LOGE(context->GetNodeName(), "normalize axes failed"), return ge::GRAPH_PARAM_INVALID);

    const bool keepDims = GetKeepDimsAttr(context->GetAttrs());
    if (keepDims) {
        yShape->SetDimNum(static_cast<size_t>(rank));
        std::vector<uint8_t> reduced(static_cast<size_t>(rank), 0U);
        for (int64_t axis : normalizedAxes) {
            reduced[static_cast<size_t>(axis)] = 1U;
        }
        for (int64_t axis = 0; axis < rank; ++axis) {
            const int64_t dim = (reduced[static_cast<size_t>(axis)] != 0U) ? 1 : xShape->GetDim(static_cast<size_t>(axis));
            yShape->SetDim(static_cast<size_t>(axis), dim);
        }
        if (rank == 0) {
            yShape->SetScalar();
        }
        return ge::GRAPH_SUCCESS;
    }

    if (normalizedAxes.size() == static_cast<size_t>(rank)) {
        yShape->SetScalar();
        return ge::GRAPH_SUCCESS;
    }

    yShape->SetDimNum(0U);
    for (int64_t axis = 0; axis < rank; ++axis) {
        if (!std::binary_search(normalizedAxes.begin(), normalizedAxes.end(), axis)) {
            yShape->AppendDim(xShape->GetDim(static_cast<size_t>(axis)));
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ReduceLogSumExp(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_INFERSHAPE(ReduceLogSumExp)
    .InferShape(InferShape4ReduceLogSumExp)
    .InferDataType(InferDataType4ReduceLogSumExp)
    .InputsDataDependency({1});
}  // namespace ops
