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
 * \file reduce_log_sum_exp_tiling_arch35.cpp
 * \brief tiling implementation for reduce_log_sum_exp
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../reduce_log_sum_exp_tiling.h"

namespace optiling {
namespace {
struct ReduceLogSumExpCompileInfo {};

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

static uint32_t GetDtypeCode(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT16:
            return kReduceLogSumExpDtypeFp16;
        case ge::DT_FLOAT:
            return kReduceLogSumExpDtypeFp32;
        case ge::DT_BF16:
            return kReduceLogSumExpDtypeBf16;
        default:
            return kReduceLogSumExpDtypeFp32;
    }
}

static uint32_t GetDtypeBytes(ge::DataType dataType)
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return 4U;
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            return 2U;
        default:
            return 4U;
    }
}

static uint32_t FloorPow2U32(uint64_t value)
{
    uint32_t result = 1U;
    while ((static_cast<uint64_t>(result) << 1U) <= value) {
        result <<= 1U;
    }
    return result;
}

template <typename TShape>
static bool FillDimsAndStrides(const TShape& shape, std::array<uint64_t, kReduceLogSumExpMaxRank>& dims,
                               std::array<uint64_t, kReduceLogSumExpMaxRank>& strides, uint64_t& totalNumel)
{
    dims.fill(1U);
    strides.fill(0U);

    const int64_t rank = static_cast<int64_t>(shape.GetDimNum());
    if (rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank)) {
        return false;
    }
    if (rank == 0) {
        totalNumel = 1U;
        return true;
    }

    uint64_t runningStride = 1U;
    totalNumel = 1U;
    for (int64_t axis = rank - 1; axis >= 0; --axis) {
        const int64_t dim = shape.GetDim(static_cast<size_t>(axis));
        if (dim < 0) {
            return false;
        }
        dims[static_cast<size_t>(axis)] = static_cast<uint64_t>(dim);
        strides[static_cast<size_t>(axis)] = runningStride;
        runningStride *= static_cast<uint64_t>(dim);
        totalNumel *= static_cast<uint64_t>(dim);
    }
    return true;
}

static uint64_t BuildReducedMask(const std::vector<int64_t>& normalizedAxes)
{
    uint64_t reducedMask = 0U;
    for (int64_t axis : normalizedAxes) {
        reducedMask |= (1ULL << static_cast<uint64_t>(axis));
    }
    return reducedMask;
}

static bool IsConsecutiveAxes(const std::vector<int64_t>& normalizedAxes)
{
    if (normalizedAxes.empty()) {
        return true;
    }
    for (size_t i = 1; i < normalizedAxes.size(); ++i) {
        if (normalizedAxes[i] != normalizedAxes[i - 1] + 1) {
            return false;
        }
    }
    return true;
}

static uint64_t ProductForAxes(const std::array<uint64_t, kReduceLogSumExpMaxRank>& dims,
                               const std::vector<int64_t>& axes)
{
    uint64_t product = 1U;
    for (int64_t axis : axes) {
        product *= dims[static_cast<size_t>(axis)];
    }
    return product;
}

static uint64_t ProductForRange(const std::array<uint64_t, kReduceLogSumExpMaxRank>& dims, int64_t begin, int64_t end)
{
    uint64_t product = 1U;
    for (int64_t axis = begin; axis < end; ++axis) {
        product *= dims[static_cast<size_t>(axis)];
    }
    return product;
}

static uint64_t AlignUpU64(uint64_t value, uint64_t align)
{
    if (align == 0U) {
        return value;
    }
    return (value + align - 1U) / align * align;
}

static void SaveTiling(gert::TilingContext* context, ReduceLogSumExpTilingData& tiling)
{
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
}

static ge::graphStatus Tiling4ReduceLogSumExp(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* xShape = context->GetInputShape(0);
    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    const auto* xDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesTensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, xDesc);

    const auto& storageShape = xShape->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(storageShape.GetDimNum());
    OP_CHECK_IF(rank < 0 || rank > static_cast<int64_t>(kReduceLogSumExpMaxRank),
                OP_LOGE(context->GetNodeName(), "rank %ld is invalid", rank), return ge::GRAPH_PARAM_INVALID);

    std::vector<int64_t> normalizedAxes;
    OP_CHECK_IF(!GetNormalizedAxes(axesTensor, rank, normalizedAxes),
                OP_LOGE(context->GetNodeName(), "normalize axes failed"), return ge::GRAPH_PARAM_INVALID);

    std::array<uint64_t, kReduceLogSumExpMaxRank> dims;
    std::array<uint64_t, kReduceLogSumExpMaxRank> strides;
    uint64_t totalNumel = 1U;
    OP_CHECK_IF(!FillDimsAndStrides(storageShape, dims, strides, totalNumel),
                OP_LOGE(context->GetNodeName(), "fill dims and strides failed"), return ge::GRAPH_PARAM_INVALID);

    const bool keepDims = GetKeepDimsAttr(context->GetAttrs());
    const uint64_t reducedMask = BuildReducedMask(normalizedAxes);
    uint64_t reduceCount = ProductForAxes(dims, normalizedAxes);
    uint64_t outputCount = 1U;
    for (int64_t axis = 0; axis < rank; ++axis) {
        if ((reducedMask & (1ULL << static_cast<uint64_t>(axis))) == 0U) {
            outputCount *= dims[static_cast<size_t>(axis)];
        }
    }
    if (normalizedAxes.size() == static_cast<size_t>(rank)) {
        outputCount = 1U;
        reduceCount = totalNumel;
    }

    uint64_t outerSize = 1U;
    uint64_t innerSize = 1U;
    uint32_t modeKey = kReduceLogSumExpModeGeneric;
    if (normalizedAxes.size() == static_cast<size_t>(rank)) {
        modeKey = kReduceLogSumExpModeAllReduce;
    } else if (IsConsecutiveAxes(normalizedAxes)) {
        modeKey = kReduceLogSumExpModeConsecutive;
        if (!normalizedAxes.empty()) {
            const int64_t beginAxis = normalizedAxes.front();
            const int64_t endAxis = normalizedAxes.back() + 1;
            outerSize = ProductForRange(dims, 0, beginAxis);
            innerSize = ProductForRange(dims, endAxis, rank);
        }
    }

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC platform(platformInfo);
    uint32_t blockDim = static_cast<uint32_t>(platform.GetCoreNumAiv());
    if (blockDim == 0U) {
        blockDim = platform.GetCoreNum();
    }
    if (blockDim == 0U) {
        blockDim = static_cast<uint32_t>(platform.GetCoreNumAic());
    }
    if (blockDim == 0U) {
        blockDim = 1U;
    }

    uint64_t taskCount = (modeKey == kReduceLogSumExpModeAllReduce) ? ((totalNumel == 0U) ? 1U : totalNumel)
                                                                    : ((outputCount == 0U) ? 1U : outputCount);
    if (taskCount < static_cast<uint64_t>(blockDim)) {
        blockDim = static_cast<uint32_t>(taskCount);
    }
    if (modeKey == kReduceLogSumExpModeAllReduce || modeKey == kReduceLogSumExpModeGeneric) {
        blockDim = 1U;
    } else if (modeKey == kReduceLogSumExpModeConsecutive && innerSize > 1U && reduceCount > 1U &&
               outputCount <= 512U) {
        blockDim = 1U;
    } else if (modeKey == kReduceLogSumExpModeConsecutive && innerSize > 1U &&
               outerSize < static_cast<uint64_t>(blockDim)) {
        blockDim = FloorPow2U32(outerSize == 0U ? 1U : outerSize);
    }
    if (reduceCount == 1U && blockDim > 8U) {
        blockDim = 8U;
    }
    if (blockDim == 0U) {
        blockDim = 1U;
    }

    ReduceLogSumExpTilingData tiling;
    tiling.set_mode_key(modeKey);
    tiling.set_dtype_code(GetDtypeCode(xDesc->GetDataType()));
    tiling.set_keep_dims(keepDims ? 1U : 0U);
    tiling.set_rank(static_cast<uint32_t>(rank));
    tiling.set_block_dim(blockDim);
    tiling.set_reserved0(0U);
    tiling.set_reduced_mask(reducedMask);
    tiling.set_total_numel(totalNumel);
    tiling.set_output_count(outputCount);
    tiling.set_reduce_count(reduceCount);
    tiling.set_outer_size(outerSize);
    tiling.set_inner_size(innerSize);
    tiling.set_input_dims(dims.data());
    tiling.set_input_strides(strides.data());

    context->SetBlockDim(blockDim);
    context->SetTilingKey(0U);
    SaveTiling(context, tiling);

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    size_t workspaceSize = 0U;
    if (blockDim > 1U) {
        if (modeKey == kReduceLogSumExpModeAllReduce) {
            workspaceSize = static_cast<size_t>(blockDim + 1U) * 32U;
        } else if (modeKey == kReduceLogSumExpModeConsecutive && innerSize > 1U) {
            const uint64_t dtypeBytes = static_cast<uint64_t>(GetDtypeBytes(xDesc->GetDataType()));
            const uint64_t alignElems = 32U / dtypeBytes;
            const uint64_t outputsPerCore =
                (outputCount == 0U) ? 1U
                                    : ((outputCount + static_cast<uint64_t>(blockDim) - 1U) /
                                       static_cast<uint64_t>(blockDim));
            const uint64_t stageChunkElems = AlignUpU64(outputsPerCore, alignElems);
            workspaceSize = static_cast<size_t>(stageChunkElems * static_cast<uint64_t>(blockDim) * dtypeBytes);
        }
    }
    workspaceSizes[0] = workspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ReduceLogSumExp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
}  // namespace

IMPL_OP_OPTILING(ReduceLogSumExp)
    .Tiling(Tiling4ReduceLogSumExp)
    .TilingParse<ReduceLogSumExpCompileInfo>(TilingPrepare4ReduceLogSumExp)
    .TilingInputsDataDependency({1});
}  // namespace optiling
