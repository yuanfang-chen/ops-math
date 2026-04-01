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
 * \file top_k_v2_tiling.cpp
 * \brief TopKV2 ascend910b specialized template tiling implementation
 */

#include "top_k_v2_tiling.h"
#include <cmath>
#include <cstring>
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"

namespace optiling {

// Compile-time constants matching kernel side
static constexpr uint32_t TOTAL_ELEMENTS = 154256400;
static constexpr uint32_t K = 794880;
static constexpr uint32_t NUM_TILE_DATA = 960;
static constexpr uint32_t BF16_SIZE = 2;
static constexpr uint32_t INT32_SIZE = 4;
static constexpr uint32_t ALIGN_32B = 32;
static constexpr uint32_t FLOAT_SIZE = 4;
static constexpr uint32_t MERGE_CHUNK_SIZE = 960;  // Must evenly divide K(794880): 794880/960=828
static constexpr uint32_t TILING_KEY_910B_BF16_INT32 = 5002;

static inline uint32_t AlignUp(uint32_t value, uint32_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

static ge::graphStatus TilingPrepare4TopKV2_910b(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<TopKV2CompileInfo910b>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = ubSize;

    OP_CHECK_IF(
        compileInfo->coreNum <= 0,
        OP_LOGE(context->GetNodeName(), "TopKV2 910b GetHardwareInfo Failed, coreNum: %u", compileInfo->coreNum),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4TopKV2_910b(gert::TilingContext* context)
{
    auto compileInfo = reinterpret_cast<const TopKV2CompileInfo910b*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    uint32_t coreNum = compileInfo->coreNum;

    // Compute per-core element distribution
    uint32_t perCoreElements = TOTAL_ELEMENTS / coreNum;
    uint32_t tailCoreElements = TOTAL_ELEMENTS - perCoreElements * (coreNum - 1);

    // Tile parameters
    uint32_t numTileDataSize = NUM_TILE_DATA;
    uint32_t tileNum = (perCoreElements + numTileDataSize - 1) / numTileDataSize;
    uint32_t tailTileSize = perCoreElements % numTileDataSize;
    if (tailTileSize == 0) {
        tailTileSize = numTileDataSize;
    }

    // Merge stages = ceil(log2(coreNum))
    uint32_t mergeStages = 0;
    uint32_t tmp = coreNum;
    while (tmp > 1) {
        tmp = (tmp + 1) / 2;
        mergeStages++;
    }

    // ── Compute TopK tiling via TopKTilingFunc ──
    // For LocalTopK: inner = numTileDataSize (already 32-aligned: 960/32=30), k = numTileDataSize
    uint32_t alignedInner = AlignUp(numTileDataSize, ALIGN_32B / FLOAT_SIZE);

    TopKV2TilingData910b tilingData;

    AscendC::TopKTilingFunc(ascendcPlatform,
        static_cast<int32_t>(alignedInner),  // inner (must be multiple of 32)
        1,                                     // outter
        static_cast<int32_t>(numTileDataSize), // k
        FLOAT_SIZE,                            // dataTypeSize
        false,                                 // isInitIndex
        AscendC::TopKMode::TOPK_NORMAL,
        true,                                  // isLargest
        tilingData.localTopkTiling);

    // For MergePair: inner = 2 * mergeChunkSize (concatenated), k = mergeChunkSize
    uint32_t mergeInner = AlignUp(2 * MERGE_CHUNK_SIZE, ALIGN_32B / FLOAT_SIZE);

    AscendC::TopKTilingFunc(ascendcPlatform,
        static_cast<int32_t>(mergeInner),      // inner (must be multiple of 32)
        1,                                       // outter
        static_cast<int32_t>(MERGE_CHUNK_SIZE),  // k
        FLOAT_SIZE,                              // dataTypeSize
        true,                                    // isInitIndex
        AscendC::TopKMode::TOPK_NORMAL,
        true,                                    // isLargest
        tilingData.mergeTopkTiling);

    // ── Compute TopK API tmpBuffer size ──
    uint32_t maxTmpSizeLocal = 0;
    uint32_t minTmpSizeLocal = 0;
    bool tmpOk = AscendC::GetTopKMaxMinTmpSize(
        ascendcPlatform,
        static_cast<int32_t>(alignedInner),  // inner
        1,                                     // outter
        false,                                 // isReuseSource
        false,                                 // isInitIndex
        AscendC::TopKMode::TOPK_NORMAL,
        true,                                  // isLargest
        FLOAT_SIZE,                            // dataTypeSize
        maxTmpSizeLocal, minTmpSizeLocal);
    OP_CHECK_IF(!tmpOk,
        OP_LOGE(context->GetNodeName(), "GetTopKMaxMinTmpSize failed for local"),
        return ge::GRAPH_FAILED);

    uint32_t maxTmpSizeMerge = 0;
    uint32_t minTmpSizeMerge = 0;
    tmpOk = AscendC::GetTopKMaxMinTmpSize(
        ascendcPlatform,
        static_cast<int32_t>(mergeInner),  // inner
        1,                                   // outter
        false,                               // isReuseSource
        true,                                // isInitIndex
        AscendC::TopKMode::TOPK_NORMAL,
        true,                                // isLargest
        FLOAT_SIZE,                          // dataTypeSize
        maxTmpSizeMerge, minTmpSizeMerge);
    OP_CHECK_IF(!tmpOk,
        OP_LOGE(context->GetNodeName(), "GetTopKMaxMinTmpSize failed for merge"),
        return ge::GRAPH_FAILED);

    uint32_t topkApiTmpSize = std::max(maxTmpSizeLocal, maxTmpSizeMerge);

    // Fill tiling data
    tilingData.set_coreNum(coreNum);
    tilingData.set_perCoreElements(perCoreElements);
    tilingData.set_tailCoreElements(tailCoreElements);
    tilingData.set_numTileDataSize(numTileDataSize);
    tilingData.set_tileNum(tileNum);
    tilingData.set_tailTileSize(tailTileSize);
    tilingData.set_mergeStages(mergeStages);
    tilingData.set_mergeChunkSize(MERGE_CHUNK_SIZE);
    tilingData.set_topkApiTmpSize(topkApiTmpSize);

    context->SetTilingKey(TILING_KEY_910B_BF16_INT32);
    context->SetBlockDim(coreNum);

    // Workspace calculation:
    // Phase Local: coreNum * K * (bf16 + int32) = coreNum * K * 6
    // Phase Merge: 3 * K * (bf16 + int32) = 3 * K * 6
    uint64_t localResultSize = static_cast<uint64_t>(coreNum) * K * (BF16_SIZE + INT32_SIZE);
    uint64_t mergeBufferSize = 3ULL * K * (BF16_SIZE + INT32_SIZE);
    uint64_t workspaceAligned = ((localResultSize + mergeBufferSize) + ALIGN_32B - 1) / ALIGN_32B * ALIGN_32B;

    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = static_cast<size_t>(workspaceAligned);

    tilingData.SaveToBuffer(
        context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(TopKV2)
    .Tiling(Tiling4TopKV2_910b)
    .TilingParse<TopKV2CompileInfo910b>(TilingPrepare4TopKV2_910b);

}  // namespace optiling
