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
 * \file reduce_all_tiling.cpp
 * \brief ReduceAll tiling function implementation
 */

#include <algorithm>
#include <cmath>
#include <vector>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling_base/tiling_util.h"
#include "../op_kernel/reduce_all_tiling_data.h"
#include "../op_kernel/reduce_all_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t MAX_DIMS = 8;
const uint32_t BUFFER_FACTOR = 6;
const uint32_t MIN_TILE_SIZE = 256;

struct ReduceAllCompileInfo {};

struct Segment {
    char type;
    uint64_t size;
};

static inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

static uint32_t ComputeOptimalInnerSize(uint32_t D, uint32_t targetInner)
{
    if (D <= targetInner) {
        return D;
    }

    uint32_t bestFactor = 1;
    uint32_t sqrtD = static_cast<uint32_t>(std::sqrt(static_cast<double>(D)));

    for (uint32_t factor = 1; factor <= sqrtD; ++factor) {
        if (D % factor == 0) {
            if (factor <= targetInner && factor > bestFactor) {
                if (factor % BLOCK_SIZE == 0 || bestFactor % BLOCK_SIZE != 0) {
                    bestFactor = factor;
                }
            }

            uint32_t complementFactor = D / factor;
            if (complementFactor <= targetInner && complementFactor > bestFactor) {
                if (complementFactor % BLOCK_SIZE == 0 || bestFactor % BLOCK_SIZE != 0) {
                    bestFactor = complementFactor;
                }
            }
        }
    }

    return bestFactor;
}

static bool ParseAndValidate(const gert::Shape& inputShape,
                             const int64_t* axesData,
                             size_t axesCount,
                             uint64_t& totalInputSize,
                             std::vector<int64_t>& normalizedAxes,
                             bool& hasZeroDim,
                             bool& isFullReduce)
{
    int64_t ndim = static_cast<int64_t>(inputShape.GetDimNum());

    totalInputSize = 1;
    hasZeroDim = false;
    for (size_t i = 0; i < inputShape.GetDimNum(); ++i) {
        int64_t dimVal = inputShape.GetDim(i);
        if (dimVal == 0) {
            hasZeroDim = true;
        }
        totalInputSize *= static_cast<uint64_t>(dimVal);
    }

    if (axesCount == 0) {
        isFullReduce = true;
        normalizedAxes.clear();
        for (int64_t i = 0; i < ndim; ++i) {
            normalizedAxes.push_back(i);
        }
        return true;
    }

    normalizedAxes.clear();
    normalizedAxes.reserve(axesCount);

    for (size_t i = 0; i < axesCount; ++i) {
        int64_t axis = axesData[i];

        if (axis < 0) {
            axis += ndim;
        }

        if (axis < 0 || axis >= ndim) {
            return false;
        }

        if (std::find(normalizedAxes.begin(), normalizedAxes.end(), axis) != normalizedAxes.end()) {
            return false;
        }

        normalizedAxes.push_back(axis);
    }

    std::sort(normalizedAxes.begin(), normalizedAxes.end());
    isFullReduce = (normalizedAxes.size() == static_cast<size_t>(ndim));

    return true;
}

static void BuildSegments(const gert::Shape& inputShape,
                          const std::vector<int64_t>& normalizedAxes,
                          std::vector<Segment>& segments,
                          char& innermostType)
{
    size_t ndim = inputShape.GetDimNum();

    if (ndim == 0) {
        segments.clear();
        innermostType = 'K';
        return;
    }

    std::vector<char> axisTypes(ndim, 'K');
    for (int64_t axis : normalizedAxes) {
        axisTypes[static_cast<size_t>(axis)] = 'R';
    }

    segments.clear();

    char currentType = axisTypes[ndim - 1];
    uint64_t currentSize = static_cast<uint64_t>(inputShape.GetDim(ndim - 1));

    for (int64_t i = static_cast<int64_t>(ndim) - 2; i >= 0; --i) {
        size_t idx = static_cast<size_t>(i);
        if (axisTypes[idx] == currentType) {
            currentSize *= static_cast<uint64_t>(inputShape.GetDim(idx));
        } else {
            segments.insert(segments.begin(), Segment{currentType, currentSize});
            currentType = axisTypes[idx];
            currentSize = static_cast<uint64_t>(inputShape.GetDim(idx));
        }
    }

    segments.insert(segments.begin(), Segment{currentType, currentSize});
    innermostType = segments.empty() ? 'K' : segments.back().type;
}

static void NormalizeTo8D(const std::vector<Segment>& segments,
                          char innermostType,
                          ReduceAllTilingData* tiling)
{
    std::vector<char> targetTypes(MAX_DIMS);
    if (innermostType == 'R') {
        tiling->isKRKR = 1;
        for (uint32_t i = 0; i < MAX_DIMS; ++i) {
            targetTypes[i] = (i % 2 == 0) ? 'R' : 'K';
        }
    } else {
        tiling->isKRKR = 0;
        for (uint32_t i = 0; i < MAX_DIMS; ++i) {
            targetTypes[i] = (i % 2 == 0) ? 'K' : 'R';
        }
    }

    for (uint32_t i = 0; i < MAX_DIMS; ++i) {
        tiling->dims[i] = 1;
    }

    if (!segments.empty()) {
        int64_t segIdx = static_cast<int64_t>(segments.size()) - 1;
        uint32_t dimIdx = 0;

        while (segIdx >= 0 && dimIdx < MAX_DIMS) {
            const Segment& seg = segments[static_cast<size_t>(segIdx)];
            char expectedType = targetTypes[dimIdx];

            if (seg.type == expectedType) {
                tiling->dims[dimIdx] = static_cast<uint32_t>(seg.size);
                --segIdx;
                ++dimIdx;
            } else {
                ++dimIdx;
            }
        }
    }

    uint64_t productK = 1;
    uint64_t productR = 1;

    for (uint32_t i = 0; i < MAX_DIMS; ++i) {
        if (targetTypes[i] == 'K') {
            productK *= tiling->dims[i];
        } else {
            productR *= tiling->dims[i];
        }
    }

    tiling->totalOutputSize = productK;
    tiling->reduceSize = productR;
}

static void ComputeTileStructure(ReduceAllTilingData* tiling)
{
    uint32_t splitAxisIndex = tiling->splitAxisIndex;

    auto getType = [tiling](uint32_t i) -> char {
        if (tiling->isKRKR) {
            return (i % 2 == 0) ? 'R' : 'K';
        } else {
            return (i % 2 == 0) ? 'K' : 'R';
        }
    };

    uint32_t tileK = 1;
    uint32_t tileR = 1;

    for (uint32_t i = 0; i < splitAxisIndex; ++i) {
        if (getType(i) == 'K') {
            tileK *= tiling->dims[i];
        } else {
            tileR *= tiling->dims[i];
        }
    }

    if (getType(splitAxisIndex) == 'K') {
        tileK *= tiling->splitAxisInner;
    } else {
        tileR *= tiling->splitAxisInner;
    }

    tiling->tileKSize = tileK;
    tiling->tileRSize = tileR;

    uint32_t leftK = 1;
    uint32_t leftR = 1;

    if (getType(splitAxisIndex) == 'K') {
        leftK = tiling->splitAxisOuter;
    } else {
        leftR = tiling->splitAxisOuter;
    }

    for (uint32_t i = splitAxisIndex + 1; i < MAX_DIMS; ++i) {
        if (getType(i) == 'K') {
            leftK *= tiling->dims[i];
        } else {
            leftR *= tiling->dims[i];
        }
    }

    tiling->leftKSize = leftK;
    tiling->leftRSize = leftR;
}

static void ComputeTilingSplit(ReduceAllTilingData* tiling, uint64_t ubSize)
{
    uint32_t maxTileSize = static_cast<uint32_t>(ubSize / BUFFER_FACTOR);
    maxTileSize = (maxTileSize / BLOCK_SIZE) * BLOCK_SIZE;

    if (maxTileSize < MIN_TILE_SIZE) {
        maxTileSize = MIN_TILE_SIZE;
    }

    uint64_t accumSize = 1;
    int32_t splitAxisIndex = -1;

    for (uint32_t i = 0; i < MAX_DIMS; ++i) {
        uint64_t newSize = accumSize * tiling->dims[i];

        if (newSize <= maxTileSize) {
            accumSize = newSize;
        } else {
            splitAxisIndex = static_cast<int32_t>(i);
            break;
        }
    }

    if (splitAxisIndex == -1) {
        splitAxisIndex = MAX_DIMS - 1;
        tiling->splitAxisIndex = static_cast<uint32_t>(splitAxisIndex);
        tiling->splitAxisOuter = 1;
        tiling->splitAxisInner = tiling->dims[splitAxisIndex];
        tiling->tileSize = static_cast<uint32_t>(tiling->totalInputSize);
    } else {
        tiling->splitAxisIndex = static_cast<uint32_t>(splitAxisIndex);

        uint32_t D = tiling->dims[splitAxisIndex];
        uint32_t targetInner = static_cast<uint32_t>(maxTileSize / accumSize);

        uint32_t C2 = ComputeOptimalInnerSize(D, targetInner);
        uint32_t C1 = D / C2;

        tiling->splitAxisOuter = C1;
        tiling->splitAxisInner = C2;
        tiling->tileSize = static_cast<uint32_t>(C2 * accumSize);
    }

    uint64_t leftProduct = 1;
    for (uint32_t i = tiling->splitAxisIndex + 1; i < MAX_DIMS; ++i) {
        leftProduct *= tiling->dims[i];
    }
    tiling->totalTileCount = static_cast<uint32_t>(tiling->splitAxisOuter * leftProduct);

    ComputeTileStructure(tiling);

    tiling->tileSizeAligned = AlignUp(tiling->tileSize, BLOCK_SIZE);
    tiling->rightPadding = tiling->tileSizeAligned - tiling->tileSize;
    tiling->outputSizeAligned = AlignUp(static_cast<uint32_t>(tiling->totalOutputSize), BLOCK_SIZE);
}

static void ComputeCoreAllocation(ReduceAllTilingData* tiling, uint32_t availableCores)
{
    if (tiling->isAllReduce) {
        if (tiling->totalInputSize >= static_cast<uint64_t>(tiling->tileSize) * availableCores) {
            tiling->coreNum = availableCores;
        } else {
            uint32_t neededCores = static_cast<uint32_t>(tiling->totalInputSize / tiling->tileSize);
            tiling->coreNum = (neededCores > 0) ? neededCores : 1;
        }
    } else {
        uint32_t groupCount = tiling->leftKSize;

        if (groupCount >= availableCores) {
            tiling->coreNum = availableCores;
        } else {
            tiling->coreNum = (groupCount > 0) ? groupCount : 1;
        }
    }

    if (tiling->coreNum == 0) {
        tiling->coreNum = 1;
    }
}

static void HandleEdgeCases(ReduceAllTilingData* tiling, bool hasZeroDim, bool isFullReduce)
{
    if (hasZeroDim || tiling->totalInputSize == 0) {
        tiling->isEmptyInput = 1;
        if (isFullReduce) {
            tiling->totalOutputSize = 1;
        }
        tiling->outputSizeAligned = AlignUp(static_cast<uint32_t>(tiling->totalOutputSize), BLOCK_SIZE);
        return;
    }

    if (isFullReduce) {
        tiling->isAllReduce = 1;
        tiling->totalOutputSize = 1;
        tiling->outputSizeAligned = AlignUp(1, BLOCK_SIZE);
    }

    tiling->isEmptyInput = 0;
}

static ge::graphStatus TilingParseForReduceAll([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReduceAllTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    const gert::StorageShape* selfShape = context->GetInputShape(0);
    OP_CHECK_IF(selfShape == nullptr, OP_LOGE(context, "selfShape is nullptr"), return ge::GRAPH_FAILED);
    const gert::Shape& inputShape = selfShape->GetStorageShape();

    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    OP_CHECK_IF(axesTensor == nullptr, OP_LOGE(context, "axesTensor is nullptr"), return ge::GRAPH_FAILED);
    const int64_t* axesData = axesTensor->GetData<int64_t>();
    size_t axesCount = static_cast<size_t>(axesTensor->GetShapeSize());

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t availableCores = ascendcPlatform.GetCoreNum();

    ReduceAllTilingData* tiling = context->GetTilingData<ReduceAllTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReduceAllTilingData), 0, sizeof(ReduceAllTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->isAllReduce = 0;
    tiling->isEmptyInput = 0;
    tiling->isKRKR = 1;
    for (uint32_t i = 0; i < MAX_DIMS; ++i) {
        tiling->dims[i] = 1;
    }

    uint64_t totalInputSize = 0;
    std::vector<int64_t> normalizedAxes;
    bool hasZeroDim = false;
    bool isFullReduce = false;

    if (!ParseAndValidate(inputShape, axesData, axesCount, totalInputSize,
                          normalizedAxes, hasZeroDim, isFullReduce)) {
        OP_LOGE(context, "ParseAndValidate failed");
        return ge::GRAPH_FAILED;
    }
    tiling->totalInputSize = totalInputSize;

    if (hasZeroDim || totalInputSize == 0) {
        tiling->isEmptyInput = 1;
        tiling->isAllReduce = isFullReduce ? 1 : 0;

        if (isFullReduce) {
            tiling->totalOutputSize = 1;
        } else {
            uint64_t outputSize = 1;
            for (size_t i = 0; i < inputShape.GetDimNum(); ++i) {
                bool isReduceAxis = std::find(normalizedAxes.begin(), normalizedAxes.end(),
                                              static_cast<int64_t>(i)) != normalizedAxes.end();
                if (!isReduceAxis) {
                    outputSize *= static_cast<uint64_t>(inputShape.GetDim(i));
                }
            }
            tiling->totalOutputSize = (outputSize > 0) ? outputSize : 1;
        }

        tiling->outputSizeAligned = AlignUp(static_cast<uint32_t>(tiling->totalOutputSize), BLOCK_SIZE);
        tiling->coreNum = 1;

        context->SetBlockDim(tiling->coreNum);
        uint32_t tilingKey = GET_TPL_TILING_KEY(REDUCE_ALL_KEY_INT8);
        context->SetTilingKey(tilingKey);

        OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    std::vector<Segment> segments;
    char innermostType;
    BuildSegments(inputShape, normalizedAxes, segments, innermostType);

    NormalizeTo8D(segments, innermostType, tiling);

    ComputeTilingSplit(tiling, ubSize);

    HandleEdgeCases(tiling, hasZeroDim, isFullReduce);

    ComputeCoreAllocation(tiling, availableCores);

    context->SetBlockDim(tiling->coreNum);

    uint32_t tilingKey = GET_TPL_TILING_KEY(REDUCE_ALL_KEY_INT8);
    context->SetTilingKey(tilingKey);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ReduceAll).Tiling(ReduceAllTilingFunc).TilingParse<ReduceAllCompileInfo>(TilingParseForReduceAll);

}  // namespace optiling