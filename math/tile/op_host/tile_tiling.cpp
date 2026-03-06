/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "tile_tiling.h"
#include <vector>
#include <cstring>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#ifdef OPS_LOG_E
#define TILE_LOG_ERROR(fmt, ...) OPS_LOG_E("Tile", fmt, ##__VA_ARGS__)
#else
#include <cstdio>
#define TILE_LOG_ERROR(fmt, ...) fprintf(stderr, "[ERROR][Tile] " fmt "\n", ##__VA_ARGS__)
#endif

static constexpr int32_t TILE_DEFAULT_BLOCK_DIM = 24;
static constexpr int32_t TILE_DEFAULT_UB_SIZE = 192 * 1024;
static constexpr int32_t TILE_BUFFER_NUM = 3;

static void TileMergeDims(std::vector<int32_t> &shape, std::vector<int32_t> &multiples)
{
    bool changed = true;
    while (changed) {
        changed = false;
        for (int32_t idx = static_cast<int32_t>(shape.size()) - 1; idx >= 1; idx--) {
            if (multiples[idx] == 1) {
                shape[idx - 1] *= shape[idx];
                shape.erase(shape.begin() + idx);
                multiples.erase(multiples.begin() + idx);
                changed = true;
                break;
            }
        }
    }
    std::vector<int32_t> newShape;
    std::vector<int32_t> newMult;
    for (size_t idx = 0; idx < shape.size(); idx++) {
        if (shape[idx] == 1 && multiples[idx] == 1) {
            continue;
        }
        newShape.push_back(shape[idx]);
        newMult.push_back(multiples[idx]);
    }
    if (newShape.empty()) {
        newShape.push_back(1);
        newMult.push_back(1);
    }
    shape = newShape;
    multiples = newMult;
}

static void TileComputeTiling(TileTilingData &tilingData,
                              const std::vector<int32_t> &origShape,
                              const std::vector<int32_t> &origMult,
                              int32_t elemBytes, int32_t blockDim, int32_t ubSize)
{
    std::vector<int32_t> shape = origShape;
    std::vector<int32_t> multiples = origMult;
    TileMergeDims(shape, multiples);

    std::memset(&tilingData, 0, sizeof(tilingData));
    if (blockDim <= 0) {
        blockDim = 1;
    }
    if (elemBytes <= 0) {
        elemBytes = 1;
    }
    if (ubSize <= 0) {
        ubSize = TILE_DEFAULT_UB_SIZE;
    }

    int32_t ndim = static_cast<int32_t>(shape.size());
    tilingData.numDims = ndim;
    tilingData.elemBytes = elemBytes;
    tilingData.blockDim = blockDim;
    tilingData.ubSize = ubSize;
    tilingData.totalInputElems = 1;
    tilingData.totalOutputElems = 1;
    for (int32_t idx = 0; idx < ndim; idx++) {
        tilingData.inputShape[idx] = shape[idx];
        tilingData.multiples[idx] = multiples[idx];
        tilingData.outputShape[idx] = shape[idx] * multiples[idx];
        tilingData.totalInputElems *= shape[idx];
        tilingData.totalOutputElems *= tilingData.outputShape[idx];
    }
    tilingData.inputStrides[ndim - 1] = 1;
    tilingData.outputStrides[ndim - 1] = 1;
    for (int32_t idx = ndim - 2; idx >= 0; idx--) {
        tilingData.inputStrides[idx] = tilingData.inputStrides[idx + 1] * tilingData.inputShape[idx + 1];
        tilingData.outputStrides[idx] = tilingData.outputStrides[idx + 1] * tilingData.outputShape[idx + 1];
    }
}

namespace optiling {

static ge::graphStatus TilingForTile(gert::TilingContext *context)
{
    if (context == nullptr) {
        TILE_LOG_ERROR("TilingContext is nullptr.");
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape *inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        TILE_LOG_ERROR("GetInputShape(0) returned nullptr.");
        return ge::GRAPH_FAILED;
    }

    const gert::Tensor *multiplesTensor = context->GetInputTensor(1);
    if (multiplesTensor == nullptr) {
        TILE_LOG_ERROR("GetInputTensor(1) returned nullptr.");
        return ge::GRAPH_FAILED;
    }

    const auto *computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        TILE_LOG_ERROR("GetComputeNodeInfo() returned nullptr.");
        return ge::GRAPH_FAILED;
    }
    const auto *inputTdInfo = computeNodeInfo->GetInputTdInfo(0);
    if (inputTdInfo == nullptr) {
        TILE_LOG_ERROR("GetInputTdInfo(0) returned nullptr.");
        return ge::GRAPH_FAILED;
    }
    ge::DataType dtype = inputTdInfo->GetDataType();
    int32_t elemBytes = static_cast<int32_t>(ge::GetSizeByDataType(dtype));
    if (elemBytes <= 0) {
        TILE_LOG_ERROR("Unsupported data type, elemBytes <= 0.");
        return ge::GRAPH_FAILED;
    }

    int32_t ndim = static_cast<int32_t>(inputShape->GetStorageShape().GetDimNum());
    std::vector<int32_t> shape(ndim);
    for (int32_t idx = 0; idx < ndim; idx++) {
        shape[idx] = static_cast<int32_t>(inputShape->GetStorageShape().GetDim(idx));
    }

    const int32_t *multiplesData = reinterpret_cast<const int32_t *>(multiplesTensor->GetAddr());
    if (multiplesData == nullptr) {
        TILE_LOG_ERROR("Multiples tensor data address is nullptr.");
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape *multiplesShape = context->GetInputShape(1);
    if (multiplesShape == nullptr) {
        TILE_LOG_ERROR("GetInputShape(1) returned nullptr.");
        return ge::GRAPH_FAILED;
    }
    int32_t multiplesLen = static_cast<int32_t>(multiplesShape->GetStorageShape().GetDim(0));
    std::vector<int32_t> mult(multiplesLen);
    for (int32_t idx = 0; idx < multiplesLen; idx++) {
        mult[idx] = multiplesData[idx];
    }

    while (static_cast<int32_t>(shape.size()) < multiplesLen) {
        shape.insert(shape.begin(), 1);
    }
    while (static_cast<int32_t>(mult.size()) < static_cast<int32_t>(shape.size())) {
        mult.insert(mult.begin(), 1);
    }

    int32_t blockDim = TILE_DEFAULT_BLOCK_DIM;
    int32_t ubSize = TILE_DEFAULT_UB_SIZE;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo != nullptr) {
        platform_ascendc::PlatformAscendC ascendPlatform(platformInfo);
        blockDim = static_cast<int32_t>(ascendPlatform.GetCoreNum());
        uint64_t ubSizeVal = 0;
        ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizeVal);
        if (ubSizeVal > 0) {
            ubSize = static_cast<int32_t>(ubSizeVal);
        }
    }
    if (blockDim <= 0) {
        blockDim = 1;
    }

    int32_t bufferSize = ubSize / TILE_BUFFER_NUM;

    TileTilingData tilingData;
    TileComputeTiling(tilingData, shape, mult, elemBytes, blockDim, bufferSize);

    auto *tilingDataPtr = context->GetTilingData<TileTilingData>();
    if (tilingDataPtr == nullptr) {
        TILE_LOG_ERROR("GetTilingData returned nullptr.");
        return ge::GRAPH_FAILED;
    }
    *tilingDataPtr = tilingData;

    context->SetBlockDim(static_cast<uint32_t>(tilingData.blockDim));

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
class Tile : public OpDef {
public:
    explicit Tile(const char *name) : OpDef(name) {}
};
} // namespace ops

IMPL_OP(Tile)
    .Tiling(optiling::TilingForTile)
    .InputsDataDependency({1});
