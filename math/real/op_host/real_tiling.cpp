/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_tiling.cpp
 * \brief Real operator tiling implementation for Ascend910B
 */

#include "real_tiling.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"

namespace optiling {
using namespace Ops::Math::OpTiling;

constexpr int32_t BLOCK_SIZE = 32;
constexpr int64_t MATRIX_SIZE = 256;
constexpr int32_t OUT_SIZE = 16 * 1024;
constexpr int32_t WORK_SPACE_SIZE = 32;

class RealMemBaseTilingClass : public TilingBaseClass
{
public:
    explicit RealMemBaseTilingClass(gert::TilingContext* context) : TilingBaseClass(context)
    {}

    void Reset(gert::TilingContext* context) override
    {
        TilingBaseClass::Reset(context);
    }

protected:
    ge::graphStatus GetPlatformInfo() override
    {
        auto platformInfo = context_->GetPlatformInfo();
        if (platformInfo != nullptr) {
            auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
            npuArch_ = ascendcPlatform.GetCurNpuArch();
        } else {
            auto compileInfoPtr = reinterpret_cast<const RealCompileInfo*>(context_->GetCompileInfo());
            OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "compile info is null"), return ge::GRAPH_FAILED);
            npuArch_ = compileInfoPtr->npuArch;
        }

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetWorkspaceSize() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus DoLibApiTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    bool IsCapable() override
    {
        return (!Ops::Math::OpTiling::IsRegbaseSocVersion(context_));
    }

    ge::graphStatus DoOpTiling() override;

    ge::graphStatus PostTiling() override
    {
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus GetShapeAttrsInfo() override
    {
        return ge::GRAPH_SUCCESS;
    }

    uint64_t GetTilingKey() const override
    {
        return context_->GetTilingKey();
    }

    NpuArch npuArch_;
};

inline static int64_t CeilDiv(int64_t value, int64_t factor)
{
    int64_t valueNum = 0;
    if (factor == 0) {
        return value;
    }
    if (value % factor == 0) {
        valueNum = value / factor;
    } else {
        valueNum = value / factor + 1;
    }
    return valueNum;
}

inline static int64_t CalcAlignNumPerCore(const ge::DataType outputDtype, const gert::TilingContext* context)
{
    int32_t typeSize = ge::GetSizeByDataType(outputDtype);
    OP_CHECK_IF(
        (typeSize <= 0),
        OP_LOGE(context->GetNodeName(), "Tiling4Real typeSize is invalid %d, please check.", typeSize), return -1);
    return BLOCK_SIZE / typeSize;
}

inline static int64_t CalcMaxOutNum(const ge::DataType outDataType, const gert::TilingContext* context)
{
    int32_t outTypeSize = ge::GetSizeByDataType(outDataType);
    OP_CHECK_IF(
        (outTypeSize <= 0),
        OP_LOGE(context->GetNodeName(), "Tiling4Real outTypeSize is invalid %d, please check."), return -1);
    return OUT_SIZE / outTypeSize;
}

inline static ge::graphStatus SetTilingTilingKeyForReal(
    gert::TilingContext* context, RealTilingData& tilingData, const ge::DataType inputDtype, const ge::DataType outDataType)
{
    // Set tilingKey based on input dtype to distinguish between complex extraction and identity
    switch (inputDtype) {
        case ge::DT_COMPLEX32:
            tilingData.set_tilingKey(static_cast<int64_t>(RealTilingKey::TILINGKEY_COMPLEX32));
            break;
        case ge::DT_COMPLEX64:
            tilingData.set_tilingKey(static_cast<int64_t>(RealTilingKey::TILINGKEY_COMPLEX64));
            break;
        case ge::DT_FLOAT16:
            tilingData.set_tilingKey(static_cast<int64_t>(RealTilingKey::TILINGKEY_FLOAT16));
            break;
        case ge::DT_FLOAT:
            tilingData.set_tilingKey(static_cast<int64_t>(RealTilingKey::TILINGKEY_FLOAT));
            break;
        default:
            OP_LOGE(context->GetNodeName(), "set tilingKey fail: unsupported input dtype %d", static_cast<int>(inputDtype));
            return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

inline static ge::graphStatus SetTilingDataForReal(
    gert::TilingContext* context, RealTilingData& tilingData, const ge::DataType outDataType)
{
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    context->SetBlockDim(tilingData.get_realCoreNum());
    context->SetTilingKey(tilingData.get_tilingKey());

    size_t* workspaces = context->GetWorkspaceSizes(1);
    workspaces[0] = WORK_SPACE_SIZE;

    OP_LOGD(
        context->GetNodeName(), "tilingData is tilingKey:%ld, realCoreNum:%ld, numPerCore:%ld, tailNum:%ld",
        tilingData.get_tilingKey(), tilingData.get_realCoreNum(), tilingData.get_numPerCore(),
        tilingData.get_tailNum());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4Real(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepare4Real enter.");

    auto compileInfo = context->GetCompiledInfo<RealCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (compileInfo->totalCoreNum <= 0),
        OP_LOGE(context->GetNodeName(), "TilingPrepare4Real fail to get core num."), return ge::GRAPH_FAILED);

    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF(
        (compileInfo->ubSizePlatForm <= 0),
        OP_LOGE(context->GetNodeName(), "TilingPrepare4RealFlat fail to get ub size."), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RealMemBaseTilingClass::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "Tiling4Real enter.");

    auto xShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);

    int64_t totalLength = xShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF((totalLength == 0), OP_LOGE(context_->GetNodeName(), "Real input shape size is 0"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    ge::DataType inputDtype = inputDesc->GetDataType();
    ge::DataType outputDtype;

    // Determine output dtype based on input dtype
    if (inputDtype == ge::DT_COMPLEX32) {
        outputDtype = ge::DT_FLOAT16;
    } else if (inputDtype == ge::DT_COMPLEX64) {
        outputDtype = ge::DT_FLOAT;
    } else if (inputDtype == ge::DT_FLOAT16 || inputDtype == ge::DT_FLOAT) {
        outputDtype = inputDtype;  // identity
    } else {
        OP_LOGE(context_->GetNodeName(), "Input dtype %d is not supported", static_cast<int>(inputDtype));
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = reinterpret_cast<const RealCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    uint32_t coreNum = compileInfo->totalCoreNum;
    int64_t tmpRealCoreNum = totalLength < coreNum ? totalLength : coreNum;

    RealTilingData tilingData;
    tilingData.set_totalLength(totalLength);
    tilingData.set_realCoreNum(tmpRealCoreNum);

    // Calculate tile length based on output dtype and UB size
    int32_t outTypeSize = ge::GetSizeByDataType(outputDtype);
    int64_t ubSizePlatForm = compileInfo->ubSizePlatForm;

    // For complex types, need more UB space (2x for complex input)
    int64_t maxTileLength;
    if (inputDtype == ge::DT_COMPLEX32 || inputDtype == ge::DT_COMPLEX64) {
        maxTileLength = ubSizePlatForm / (outTypeSize * 2);  // complex input buffer
    } else {
        maxTileLength = ubSizePlatForm / outTypeSize;
    }

    int64_t alignNumPerCore = CalcAlignNumPerCore(outputDtype, context_);
    int64_t tmpNumPerCore = CeilDiv(totalLength, tmpRealCoreNum);
    tilingData.set_numPerCore(CeilDiv(tmpNumPerCore, alignNumPerCore) * alignNumPerCore);

    int64_t tailNum = totalLength - (tmpRealCoreNum - 1) * tilingData.get_numPerCore();
    tilingData.set_tailNum(tailNum);
    tilingData.set_formerNum(tmpRealCoreNum - 1);
    tilingData.set_formerLength(tilingData.get_numPerCore());
    tilingData.set_tailLength(tailNum);
    tilingData.set_tileLength(std::min(tmpNumPerCore, maxTileLength));

    OP_CHECK_IF(
        SetTilingTilingKeyForReal(context_, tilingData, inputDtype, outputDtype) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "set TilingKey fail."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        SetTilingDataForReal(context_, tilingData, outputDtype) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "set TilingData fail."), return ge::GRAPH_FAILED);

    OP_LOGD(context_->GetNodeName(), "Tiling4Real exit.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4Real(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

REGISTER_OPS_TILING_TEMPLATE(Real, RealMemBaseTilingClass, 1000);

IMPL_OP_OPTILING(Real)
    .Tiling(Tiling4Real)
    .TilingInputsDataDependency({0})
    .TilingParse<RealCompileInfo>(TilingPrepare4Real);
} // namespace optiling
