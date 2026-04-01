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
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include "adv_api/sort/topk_tiling.h"

namespace optiling {

// Compile-time constants matching kernel side
static constexpr uint32_t TOTAL_ELEMENTS = 154256400;
static constexpr uint32_t K = 794880;
static constexpr uint32_t NUM_TILE_DATA = 7680;
static constexpr uint32_t BF16_SIZE = 2;
static constexpr uint32_t INT32_SIZE = 4;
static constexpr uint32_t ALIGN_32B = 32;
static constexpr uint32_t FLOAT_SIZE = 4;
static constexpr uint32_t MERGE_CHUNK_SIZE = 4096;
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

    // Compute TopkTiling for CoreAggregate/MergePair TopK<float> calls
    // TopK input: 2 * MERGE_CHUNK_SIZE floats merged, select top MERGE_CHUNK_SIZE
    int32_t topkInner = static_cast<int32_t>(2 * MERGE_CHUNK_SIZE);
    int32_t topkOutter = 1;
    int32_t topkK = static_cast<int32_t>(MERGE_CHUNK_SIZE);

    optiling::TopkTiling topkTilingObj;
    bool tilingOk = AscendC::TopKTilingFunc(
        ascendcPlatform,
        topkInner,      // inner: length of input per row
        topkOutter,     // outter: 1 row
        topkK,          // k: select top MERGE_CHUNK_SIZE
        FLOAT_SIZE,     // dataTypeSize: float = 4
        false,          // isInitIndex: we don't provide input indices
        AscendC::TopKMode::TOPK_NORMAL,
        true,           // isLargest
        topkTilingObj);

    OP_CHECK_IF(!tilingOk,
        OP_LOGE(context->GetNodeName(), "TopKTilingFunc failed for merge chunk TopK<float>"),
        return ge::GRAPH_FAILED);

    uint32_t topKApiTmpSize = static_cast<uint32_t>(topkTilingObj.get_tmpLocalSize());

    // Fill tiling data
    TopKV2TilingData910b tilingData;
    tilingData.set_coreNum(coreNum);
    tilingData.set_perCoreElements(perCoreElements);
    tilingData.set_tailCoreElements(tailCoreElements);
    tilingData.set_numTileDataSize(numTileDataSize);
    tilingData.set_tileNum(tileNum);
    tilingData.set_tailTileSize(tailTileSize);
    tilingData.set_topKApiTmpSize(topKApiTmpSize);
    tilingData.set_mergeStages(mergeStages);
    tilingData.set_mergeChunkSize(MERGE_CHUNK_SIZE);
    tilingData.set_padding0(0);

    // Copy TopkTiling fields
    tilingData.set_tkTmpLocalSize(topkTilingObj.get_tmpLocalSize());
    tilingData.set_tkAllDataSize(topkTilingObj.get_allDataSize());
    tilingData.set_tkInnerDataSize(topkTilingObj.get_innerDataSize());
    tilingData.set_tkSortRepeat(topkTilingObj.get_sortRepeat());
    tilingData.set_tkMrgSortRepeat(topkTilingObj.get_mrgSortRepeat());
    tilingData.set_tkKAlignFourBytes(topkTilingObj.get_kAlignFourBytes());
    tilingData.set_tkKAlignTwoBytes(topkTilingObj.get_kAlignTwoBytes());
    tilingData.set_tkMaskOffset(topkTilingObj.get_maskOffset());
    tilingData.set_tkMaskVreducev2FourBytes(topkTilingObj.get_maskVreducev2FourBytes());
    tilingData.set_tkMaskVreducev2TwoBytes(topkTilingObj.get_maskVreducev2TwoBytes());
    tilingData.set_tkMrgSortSrc1offset(topkTilingObj.get_mrgSortSrc1offset());
    tilingData.set_tkMrgSortSrc2offset(topkTilingObj.get_mrgSortSrc2offset());
    tilingData.set_tkMrgSortSrc3offset(topkTilingObj.get_mrgSortSrc3offset());
    tilingData.set_tkMrgSortTwoQueueSrc1Offset(topkTilingObj.get_mrgSortTwoQueueSrc1Offset());
    tilingData.set_tkMrgFourQueueTailPara1(topkTilingObj.get_mrgFourQueueTailPara1());
    tilingData.set_tkMrgFourQueueTailPara2(topkTilingObj.get_mrgFourQueueTailPara2());
    tilingData.set_tkSrcIndexOffset(topkTilingObj.get_srcIndexOffset());
    tilingData.set_tkCopyUbToUbBlockCount(topkTilingObj.get_copyUbToUbBlockCount());
    tilingData.set_tkTopkMrgSrc1MaskSizeOffset(topkTilingObj.get_topkMrgSrc1MaskSizeOffset());
    tilingData.set_tkTopkNSmallSrcIndexOffset(topkTilingObj.get_topkNSmallSrcIndexOffset());
    tilingData.set_tkVreduceValMask0(topkTilingObj.get_vreduceValMask0());
    tilingData.set_tkVreduceValMask1(topkTilingObj.get_vreduceValMask1());
    tilingData.set_tkVreduceIdxMask0(topkTilingObj.get_vreduceIdxMask0());
    tilingData.set_tkVreduceIdxMask1(topkTilingObj.get_vreduceIdxMask1());
    tilingData.set_tkVreducehalfValMask0(topkTilingObj.get_vreducehalfValMask0());
    tilingData.set_tkVreducehalfValMask1(topkTilingObj.get_vreducehalfValMask1());
    tilingData.set_tkVreducehalfValMask2(topkTilingObj.get_vreducehalfValMask2());
    tilingData.set_tkVreducehalfValMask3(topkTilingObj.get_vreducehalfValMask3());
    tilingData.set_tkVreducehalfValMask4(topkTilingObj.get_vreducehalfValMask4());
    tilingData.set_tkVreducehalfValMask5(topkTilingObj.get_vreducehalfValMask5());
    tilingData.set_tkVreducehalfValMask6(topkTilingObj.get_vreducehalfValMask6());
    tilingData.set_tkVreducehalfValMask7(topkTilingObj.get_vreducehalfValMask7());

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
