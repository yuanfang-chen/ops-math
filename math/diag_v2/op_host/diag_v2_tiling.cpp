/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file diag_v2_tiling.cpp
 * \brief
 */
#include "diag_v2_tiling.h"

namespace optiling {

static const int32_t SIZE_1 = 1;
static const int32_t SIZE_2 = 2;
static const int32_t SIZE_4 = 4;
static const int32_t SIZE_8 = 8;
static const int32_t SIZE_16 = 16;
static const int32_t LENGTH_1024 = 1024;
static const int32_t LENGTH_128 = 128;
static const int32_t LENGTH_64 = 64;
static const int32_t LENGTH_32 = 32;

inline static ge::graphStatus DiagV2SetTilingData(gert::TilingContext* context, DiagV2TilingData& tilingData) {
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

static inline ge::graphStatus CalcAuxMatrixTiling(const int32_t typeSize, DiagV2TilingData& tilingData) {
    switch (typeSize)
    {
    case SIZE_1:
        tilingData.set_tilingKey(static_cast<int64_t>(DiagV2TilingKey::ASSIST_SIZE_1));
        tilingData.set_matrixRowLength(LENGTH_128);
        break;
    case SIZE_2:
        tilingData.set_tilingKey(static_cast<int64_t>(DiagV2TilingKey::ASSIST_SIZE_2));
        tilingData.set_matrixRowLength(LENGTH_128);
        break;
    case SIZE_4:
        tilingData.set_tilingKey(static_cast<int64_t>(DiagV2TilingKey::ASSIST_SIZE_4));
        tilingData.set_matrixRowLength(LENGTH_64);
        break;
    case SIZE_8:
        tilingData.set_tilingKey(static_cast<int64_t>(DiagV2TilingKey::ASSIST_SIZE_8));
        tilingData.set_matrixRowLength(LENGTH_64);
        break;
    case SIZE_16:
        tilingData.set_tilingKey(static_cast<int64_t>(DiagV2TilingKey::ASSIST_SIZE_16));
        tilingData.set_matrixRowLength(LENGTH_32);
        break;
    default:
        break;
    }

    return ge::GRAPH_SUCCESS;
}

static inline ge::graphStatus processDiagFlat(gert::TilingContext *context) {
    // call DiagFlat tiling for DiagV2
    return TilingDiagFlat(context);
}

static inline int64_t CalcLeastNumPerCore(const int32_t typeSize, const gert::TilingContext *context) {
    OP_TILING_CHECK((typeSize <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                                                    "Tiling4DiagV2 typeSize is invalid %d, please check.",
                                                    typeSize),
                    return -1);

    int64_t leastNumPerCore = BLOCK_SIZE / typeSize;
    return (leastNumPerCore > 0) ? leastNumPerCore : 1;
}

static ge::graphStatus Tiling4DiagV2(gert::TilingContext* context) {
    OP_LOGD(context->GetNodeName(), "Tiling4DiagV2 running begin");
    auto inputShapePtr = context->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    auto inputShape = inputShapePtr->GetStorageShape();
    OP_TILING_CHECK((inputShape.GetDimNum() != SIZE_2 && inputShape.GetDimNum() != 1),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                                                    "Tiling4DiagV2 get input shape dim(=%zu) is\
                                                     not 1 or 2, please check.", inputShape.GetDimNum()),
                    return ge::GRAPH_FAILED);
    if (inputShape.GetDimNum() == 1) {
        return processDiagFlat(context);
    }

    DiagV2TilingData tilingData;
    tilingData.set_xHeight(inputShape.GetDim(0));
    tilingData.set_xWidth(inputShape.GetDim(1));
    auto attrs = context->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* diagonalPtr = attrs->GetAttrPointer<int64_t>(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, diagonalPtr);
    const int64_t diagonal = *diagonalPtr;
    OP_TILING_CHECK((diagonal >= 0 && diagonal > tilingData.get_xWidth())
                    || (diagonal < 0 && std::abs(diagonal) > tilingData.get_xHeight()),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                                                    "Tiling4DiagV2 attr diagonal(=%ld) is wrong,\
                                                     please check. w=%ld, h=%ld", diagonal,
                                                    tilingData.get_xWidth(), tilingData.get_xHeight()),
                    return ge::GRAPH_FAILED);
    tilingData.set_gmOffset(diagonal > 0 ? diagonal : std::abs(diagonal) * tilingData.get_xWidth());
    tilingData.set_numOut((diagonal >= 0)
                           ? std::min((tilingData.get_xWidth() - diagonal), tilingData.get_xHeight())
                           : std::min((tilingData.get_xHeight() + diagonal), tilingData.get_xWidth()));
    auto inputDesc = context->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto dataType = inputDesc->GetDataType();
    const int32_t typeSize = ge::GetSizeByDataType(dataType);
    int64_t leastNumPerCore = CalcLeastNumPerCore(typeSize, context);
    OP_TILING_CHECK((leastNumPerCore <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                                                    "Tiling4DiagV2 leastNumPerCore is invalid, please check."),
                    return ge::GRAPH_FAILED);

    auto compileInfo = reinterpret_cast<const DiagV2CompileInfo*>(context->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    uint32_t coreNum = compileInfo->totalCoreNum;
    int64_t tmpRealCoreNum = tilingData.get_numOut() < coreNum ? tilingData.get_numOut() : coreNum;
    int64_t tmpCorePerNum = CeilDiv(tilingData.get_numOut(), tmpRealCoreNum);
    tilingData.set_numPerCore(CeilDiv(tmpCorePerNum, leastNumPerCore) * leastNumPerCore);
    tilingData.set_realCoreNum(CeilDiv(tilingData.get_numOut(), tilingData.get_numPerCore()));
    tilingData.set_tailNum(tilingData.get_numOut()
                           - (tilingData.get_realCoreNum() - 1) * tilingData.get_numPerCore());
    OP_TILING_CHECK(CalcAuxMatrixTiling(typeSize, tilingData) != ge::GRAPH_SUCCESS,
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(), "CalcAuxMatrixTiling fail."),
                    return ge::GRAPH_FAILED);

    OP_TILING_CHECK(DiagV2SetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                    "DiagV2SetTilingData set tiling data fail."),
                    return ge::GRAPH_FAILED);
    context->SetBlockDim(tilingData.get_realCoreNum());
    context->SetTilingKey(tilingData.get_tilingKey());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = SIZE_16 * LENGTH_1024 * LENGTH_1024;

    OP_LOGD(context->GetNodeName(), "tilingData is xWidth:%ld, xHeight:%ld, gmOffset:%ld,\
                              numOut:%ld, realCoreNum:%ld, numPerCore:%ld, tailNum:%ld,\
                              tilingKey:%ld, matrixRowLength:%ld",
                              tilingData.get_xWidth(), tilingData.get_xHeight(), tilingData.get_gmOffset(),
                              tilingData.get_numOut(), tilingData.get_realCoreNum(), tilingData.get_numPerCore(),
                              tilingData.get_tailNum(), tilingData.get_tilingKey(), tilingData.get_matrixRowLength());

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4DiagV2(gert::TilingParseContext* context) {
    auto compileInfo = GetCompileInfoPtr<DiagV2CompileInfo>(context);
    OPS_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_TILING_CHECK((compileInfo->totalCoreNum <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                    "TilingPrepare4DiagV2 fail to get core num."),
                    return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_TILING_CHECK((compileInfo->ubSizePlatForm <= 0),
                    VECTOR_INNER_ERR_REPORT_TILIING(context->GetNodeName(),
                    "TilingPrepare4DiagFlat fail to get ub size."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DiagV2).Tiling(Tiling4DiagV2).TilingParse<DiagV2CompileInfo>(TilingPrepare4DiagV2);

}  // namespace optiling
