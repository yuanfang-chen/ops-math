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
 * \file tile_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/tile_tiling_data.h"
#include "../op_kernel/tile_tiling_key.h"
#include <vector>
#include <cstring>

namespace optiling {

constexpr int32_t TILE_BUFFER_NUM = 2;

struct TileCompileInfo {};

static ge::graphStatus TilingParseForTile([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static void MergeDims(std::vector<int32_t>& shape, std::vector<int32_t>& multiples,
                      int32_t elemBytes)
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
    constexpr int32_t BLOCK_ALIGN = 32;
    while (shape.size() >= 2) {
        int32_t lastIdx = static_cast<int32_t>(shape.size()) - 1;
        if (shape[lastIdx] * elemBytes % BLOCK_ALIGN == 0) { break; }
        int32_t secLast = lastIdx - 1;
        if (multiples[secLast] != 1) { break; }
        shape[lastIdx] = shape[secLast] * shape[lastIdx];
        multiples[lastIdx] = multiples[lastIdx];
        shape.erase(shape.begin() + secLast);
        multiples.erase(multiples.begin() + secLast);
    }
    std::vector<int32_t> newShape;
    std::vector<int32_t> newMult;
    for (size_t idx = 0; idx < shape.size(); idx++) {
        if (shape[idx] == 1 && multiples[idx] == 1) {
            continue;
        }
        if (!newShape.empty() && newShape.back() == 1 && shape[idx] == 1) {
            newMult.back() *= multiples[idx];
        } else {
            newShape.push_back(shape[idx]);
            newMult.push_back(multiples[idx]);
        }
    }
    if (newShape.empty()) {
        newShape.push_back(1);
        newMult.push_back(1);
    }
    shape = newShape;
    multiples = newMult;
}

static void ComputeTilingParams(TileTilingData& tilingData, const std::vector<int32_t>& origShape,
                                const std::vector<int32_t>& origMult, int32_t elemBytes,
                                int32_t blockDim, int32_t ubSize)
{
    std::vector<int32_t> shape = origShape;
    std::vector<int32_t> multiples = origMult;
    MergeDims(shape, multiples, elemBytes);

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

    constexpr int32_t DATA_BLOCK_BYTES = 32;
    int32_t innerDim = tilingData.inputShape[ndim - 1];
    int32_t innerMult = tilingData.multiples[ndim - 1];
    int32_t outputInnerDim = innerDim * innerMult;
    int32_t outerCount = (outputInnerDim > 0) ? (tilingData.totalOutputElems / outputInnerDim) : 0;
    int32_t alignElems = (elemBytes > 0) ? (DATA_BLOCK_BYTES / elemBytes) : 1;
    if (alignElems < 1) { alignElems = 1; }
    int32_t innerDimAligned = ((innerDim + alignElems - 1) / alignElems) * alignElems;
    int32_t bufElems = (elemBytes > 0) ? (ubSize / elemBytes) : 0;
    bool splitByMult = (outerCount < blockDim && innerMult > 1 && innerDimAligned <= bufElems);
    int32_t totalWork = splitByMult ? (outerCount * innerMult) : outerCount;
    if (!splitByMult && innerDimAligned > bufElems && outerCount < blockDim) {
        int32_t chunkSize = (bufElems / alignElems) * alignElems;
        if (chunkSize > 0) {
            int32_t numChunks = (innerDim + chunkSize - 1) / chunkSize;
            totalWork = outerCount * numChunks;
        }
    }
    if (totalWork < blockDim) {
        tilingData.blockDim = (totalWork > 0) ? totalWork : 1;
    }
    if (!splitByMult) {
        int64_t outputBytes = static_cast<int64_t>(tilingData.totalOutputElems) * elemBytes;
        if (outputBytes <= 2048 && tilingData.blockDim > 1) {
            tilingData.blockDim = 1;
        }
    }
    if (splitByMult && tilingData.blockDim > outerCount && outerCount >= 2) {
        int64_t outputBytes = static_cast<int64_t>(tilingData.totalOutputElems) * elemBytes;
        if (outputBytes <= 2048) {
            tilingData.blockDim = outerCount;
        }
    }

    tilingData.repeatPeriod = 0;
    tilingData.repeatInputPeriod = 0;
    tilingData.periodsPerSource = 0;
    if (!splitByMult && ndim >= 2) {
        int32_t rowsPerCore = (outerCount + tilingData.blockDim - 1) / tilingData.blockDim;
        int32_t bestIPeriod = rowsPerCore + 1;
        int32_t bestRepeatDim = -1;
        for (int32_t d = ndim - 2; d >= 0; d--) {
            if (multiples[d] <= 1) { continue; }
            int32_t stride_d = 1;
            for (int32_t dd = d + 1; dd < ndim - 1; dd++) {
                stride_d *= tilingData.outputShape[dd];
            }
            int32_t iPeriod = shape[d] * stride_d;
            int32_t oPeriod = tilingData.outputShape[d] * stride_d;
            if (iPeriod <= 0 || iPeriod > rowsPerCore) { continue; }
            if (oPeriod <= iPeriod) { continue; }
            if (iPeriod < bestIPeriod) {
                bestIPeriod = iPeriod;
                tilingData.repeatPeriod = oPeriod;
                tilingData.repeatInputPeriod = iPeriod;
                bestRepeatDim = d;
            }
        }
        if (bestRepeatDim >= 0) {
            int32_t pps = 1;
            for (int32_t dd = 0; dd < bestRepeatDim; dd++) {
                pps *= multiples[dd];
            }
            int32_t riP = tilingData.repeatInputPeriod;
            int32_t rP = tilingData.repeatPeriod;
            int32_t totalP = (rP > 0) ? (outerCount / rP) : 0;
            int32_t nSrc = (pps > 0 && totalP > 0 && totalP % pps == 0) ? totalP / pps : 0;
            if ((nSrc >= 8 && nSrc <= tilingData.blockDim && riP >= 100 && pps <= 20)
                || (nSrc >= 8 && nSrc <= tilingData.blockDim && elemBytes == 1)
                || (nSrc > tilingData.blockDim && elemBytes <= 2 && pps <= 20
                    && (nSrc + tilingData.blockDim - 1) / tilingData.blockDim <= pps)) {
                tilingData.periodsPerSource = pps;
            }
        }
    }
}

static ge::graphStatus TileTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    const gert::StorageShape* inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dtype = inputDesc->GetDataType();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dtype, typeLength);
    int32_t elemBytes = static_cast<int32_t>(typeLength);
    OP_CHECK_IF(elemBytes <= 0, OP_LOGE(context, "unsupported data type, elemBytes <= 0"), return ge::GRAPH_FAILED);

    int32_t ndim = static_cast<int32_t>(inputShape->GetStorageShape().GetDimNum());
    std::vector<int32_t> shape(ndim);
    for (int32_t idx = 0; idx < ndim; idx++) {
        shape[idx] = static_cast<int32_t>(inputShape->GetStorageShape().GetDim(idx));
    }

    const gert::Tensor* multiplesTensor = context->GetInputTensor(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, multiplesTensor);
    const void* multiplesAddr = multiplesTensor->GetAddr();
    OP_CHECK_NULL_WITH_CONTEXT(context, multiplesAddr);

    auto multiplesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, multiplesDesc);
    ge::DataType multiplesDtype = multiplesDesc->GetDataType();

    const gert::StorageShape* multiplesShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, multiplesShape);
    int32_t multiplesLen = static_cast<int32_t>(multiplesShape->GetStorageShape().GetDim(0));
    std::vector<int32_t> mult(multiplesLen);
    if (multiplesDtype == ge::DT_INT64) {
        const int64_t* multiplesData64 = reinterpret_cast<const int64_t*>(multiplesAddr);
        for (int32_t idx = 0; idx < multiplesLen; idx++) {
            mult[idx] = static_cast<int32_t>(multiplesData64[idx]);
        }
    } else {
        const int32_t* multiplesData32 = reinterpret_cast<const int32_t*>(multiplesAddr);
        for (int32_t idx = 0; idx < multiplesLen; idx++) {
            mult[idx] = multiplesData32[idx];
        }
    }

    while (static_cast<int32_t>(shape.size()) < multiplesLen) {
        shape.insert(shape.begin(), 1);
    }
    while (static_cast<int32_t>(mult.size()) < static_cast<int32_t>(shape.size())) {
        mult.insert(mult.begin(), 1);
    }

    int32_t blockDim = static_cast<int32_t>(coreNum);
    int32_t bufferSize = static_cast<int32_t>(ubSize) / TILE_BUFFER_NUM;

    TileTilingData* tiling = context->GetTilingData<TileTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(TileTilingData), 0, sizeof(TileTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    ComputeTilingParams(*tiling, shape, mult, elemBytes, blockDim, bufferSize);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    constexpr int32_t DB = 32;
    int32_t ae = (elemBytes > 0) ? (DB / elemBytes) : 1;
    if (ae < 1) { ae = 1; }
    int32_t fID = tiling->inputShape[tiling->numDims - 1];
    int32_t fIM = tiling->multiples[tiling->numDims - 1];
    int32_t fIDA = ((fID + ae - 1) / ae) * ae;
    int32_t fOD = fID * fIM;
    bool fAligned = (fID == fIDA);
    int32_t fOC = (fOD > 0) ? (tiling->totalOutputElems / fOD) : 0;
    bool fSplit = (fOC < tiling->blockDim && fIM > 1 && fIDA <= bufferSize / elemBytes);
    int32_t fRowsPerCore = (tiling->blockDim > 0) ? ((fOC + tiling->blockDim - 1) / tiling->blockDim) : 0;
    int32_t rPre = tiling->repeatPeriod;
    int32_t riPre = tiling->repeatInputPeriod;
    bool hasRepeatBenefit = (rPre > riPre && riPre > 0 && (rPre / riPre) >= 4
        && tiling->totalInputElems > 1);
    bool useScalarMode = !fSplit && !fAligned && fIM > 1
        && fOD <= (bufferSize / elemBytes)
        && (tiling->totalInputElems > 256 || fRowsPerCore >= 256 || hasRepeatBenefit)
        && (fID <= 12 || (elemBytes >= 4 && fID <= 64));

    int32_t rP = tiling->repeatPeriod;
    int32_t riP = tiling->repeatInputPeriod;
    int32_t fBufElems = (elemBytes > 0) ? (bufferSize / elemBytes) : 0;
    bool canBuildOnce = rP > riP && riP > 1 && (rP / riP) > 1
        && riP * fOD <= fBufElems && (riP - 1) * fID + fIDA <= fBufElems;
    if (!useScalarMode && canBuildOnce && !fSplit && !fAligned && fIM > 1
        && fOD <= (bufferSize / elemBytes)
        && (tiling->totalInputElems > 256 || fRowsPerCore >= 256 || hasRepeatBenefit)
        && elemBytes <= 2 && fID <= 32 && fID % 2 == 0) {
        useScalarMode = true;
    }
    if (!useScalarMode && canBuildOnce && !fSplit && !fAligned && fIM > 1
        && fOD <= (bufferSize / elemBytes)
        && hasRepeatBenefit && elemBytes == 1 && fID <= 64) {
        useScalarMode = true;
    }
    bool useBuildOnce = useScalarMode && canBuildOnce;

    bool useDmaBuild = useBuildOnce && elemBytes >= 4 && (fID % 2) == 1 && fID >= 11
        && riP >= 50 && riP * fIDA <= fBufElems;

    bool readbackOverride = false;
    if (useDmaBuild && rP > riP && riP > 0 && (rP / riP) >= 4
        && riP * fOD <= fBufElems && fOD <= fBufElems) {
        readbackOverride = true;
    }

    int32_t gRP = rPre, gRiP = riPre;
    if (gRP <= gRiP && tiling->numDims >= 2) {
        int32_t bestIP = INT32_MAX;
        for (int32_t d = tiling->numDims - 2; d >= 0; d--) {
            if (tiling->multiples[d] <= 1) continue;
            int32_t sd = 1;
            for (int32_t dd = d + 1; dd < tiling->numDims - 1; dd++)
                sd *= tiling->outputShape[dd];
            int32_t ip = tiling->inputShape[d] * sd;
            int32_t op = tiling->outputShape[d] * sd;
            if (ip <= 0 || op <= ip) continue;
            if (ip < bestIP) { bestIP = ip; gRP = op; gRiP = ip; }
        }
    }

    bool useReadbackAmplify = !useScalarMode && !fAligned && fIM > 1
        && gRP > gRiP && gRiP > 0 && (gRP / gRiP) >= 4
        && fOD <= (bufferSize / elemBytes)
        && fID > 12 && elemBytes >= 2;

    uint64_t tilingKey;
    if (readbackOverride) {
        tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_READBACK);
    } else if (useDmaBuild) {
        tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_DMABUILD);
    } else if (useBuildOnce) {
        tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_BUILDONCE);
    } else if (useScalarMode) {
        tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_SCALAR);
    } else if (useReadbackAmplify) {
        if (gRP != rPre || gRiP != riPre) {
            tiling->repeatPeriod = gRP;
            tiling->repeatInputPeriod = gRiP;
        }
        tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_READBACK);
    } else {
        tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_DEFAULT);
        if (!fSplit && !fAligned && fIM > 1 && fOD <= fBufElems
            && tiling->numDims >= 2 && (fID <= 12 || (elemBytes >= 4 && fID <= 64))) {
            int32_t bestIP2 = INT32_MAX;
            int32_t foundRP = 0, foundRiP = 0;
            for (int32_t d = tiling->numDims - 2; d >= 0; d--) {
                if (tiling->multiples[d] <= 1) continue;
                int32_t sd = 1;
                for (int32_t dd = d + 1; dd < tiling->numDims - 1; dd++)
                    sd *= tiling->outputShape[dd];
                int32_t ip = tiling->inputShape[d] * sd;
                int32_t op = tiling->outputShape[d] * sd;
                if (ip <= 0 || op <= ip) continue;
                if ((op / ip) < 4) continue;
                bool bo = ip > 1 && ip * fOD <= fBufElems && (ip - 1) * fID + fIDA <= fBufElems;
                if (!bo) continue;
                int32_t tp = fOC / op;
                if (tp < 1) continue;
                if (ip < bestIP2) {
                    bestIP2 = ip; foundRP = op; foundRiP = ip;
                }
            }
            if (foundRP > 0 && foundRiP > 0) {
                tiling->repeatPeriod = foundRP;
                tiling->repeatInputPeriod = foundRiP;
                tilingKey = GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_BUILDONCE);
            }
        }
    }
    context->SetTilingKey(tilingKey);

    bool isPeriodBased = tilingKey == GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_BUILDONCE)
        || tilingKey == GET_TPL_TILING_KEY(TILE_TPL_SCH_MODE_DMABUILD);
    if (isPeriodBased && tiling->repeatPeriod > 0) {
        int32_t totalPeriods = fOC / tiling->repeatPeriod;
        int32_t remainder = fOC - totalPeriods * tiling->repeatPeriod;
        int32_t pps = tiling->periodsPerSource;
        int32_t neededCores = 0;
        if (pps > 0 && totalPeriods > 0 && totalPeriods % pps == 0) {
            int32_t nSrc = totalPeriods / pps;
            if (nSrc > 0 && nSrc < tiling->blockDim) {
                neededCores = nSrc + (remainder > 0 ? 1 : 0);
            }
        } else if (pps == 0) {
            neededCores = totalPeriods + (remainder > 0 ? 1 : 0);
        }
        if (neededCores > 0 && neededCores < tiling->blockDim) {
            tiling->blockDim = neededCores;
        }
    }

    context->SetBlockDim(static_cast<uint32_t>(tiling->blockDim));

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Tile)
    .Tiling(TileTilingFunc)
    .TilingParse<TileCompileInfo>(TilingParseForTile)
    .InputsDataDependency({1});
} // namespace optiling
