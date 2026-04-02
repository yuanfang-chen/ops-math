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
 * \file asin_v3_tiling_arch35.cpp
 * \brief Tiling implementation for asin_v3 operator (arch35)
 */

#include <iostream>
#include "asin_v3_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "../../op_kernel/arch35/asin_v3_dag.h"
#include "../../op_kernel/arch35/asin_v3_tiling_key.h"

using namespace ge;
using namespace AsinV3Ns;

namespace optiling {

constexpr uint64_t ASIN_V3_WORKSPACE_RESERVE_BYTE = 16777216;

ge::graphStatus AsinV3Tiling::SetTilingData()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = ASIN_V3_WORKSPACE_RESERVE_BYTE;

    // 迭代一：仅实现 fp16 分支
    if (this->inputDtype == ge::DT_FLOAT16) {
        tilingContext->SetTilingKey(ASIN_V3_TILING_KEY_FP16);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        // 预留 fp32 分支（迭代二实现）
        tilingContext->SetTilingKey(ASIN_V3_TILING_KEY_FP32);
    } else if (this->inputDtype == ge::DT_BF16) {
        // 预留 bf16 分支（迭代二实现）
        tilingContext->SetTilingKey(ASIN_V3_TILING_KEY_BF16);
    } else if (this->inputDtype == ge::DT_DOUBLE) {
        tilingContext->SetTilingKey(ASIN_V3_TILING_KEY_DOUBLE);
    }

    tilingContext->SetBlockDim(tiling->baseTiling.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AsinV3Tiling::CalcOutputDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    this->inputDtype = inputDesc->GetDataType();

    auto outputDesc = tilingContext->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();

    OP_CHECK_IF(this->inputDtype != this->outputDtype,
                OP_LOGE(tilingContext, "AsinV3 op input and output dtype not match, check fail"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AsinV3Tiling::RunTiling()
{
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    OP_CHECK_IF(CalcOutputDtype() == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext, "get output dtype failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus res = ge::GRAPH_FAILED;
    tiling = tilingContext->GetTilingData<AsinV3TilingData>();

    // 迭代一：仅实现 fp16 分支
    if (this->inputDtype == ge::DT_FLOAT16) {
        res = elewiseBaseTiling.DoTiling<AsinV3Dag<half, half>::OpDag>(tiling->baseTiling);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        // 预留 fp32 分支（迭代二实现）
        res = elewiseBaseTiling.DoTiling<AsinV3Dag<float, float>::OpDag>(tiling->baseTiling);
    } else if (this->inputDtype == ge::DT_BF16) {
        // 预留 bf16 分支（迭代二实现）
        res = elewiseBaseTiling.DoTiling<AsinV3Dag<bfloat16_t, float>::OpDag>(tiling->baseTiling);
    } else if (this->inputDtype == ge::DT_DOUBLE) {
        res = elewiseBaseTiling.DoTiling<AsinV3Dag<double, double>::OpDag>(tiling->baseTiling);
    } else {
        OP_LOGE(tilingContext, "data type check failed. getype：%d", this->inputDtype);
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(res == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext, "DoTiling failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus result = SetTilingData();
    return result;
}

static ge::graphStatus TilingForAsinV3(gert::TilingContext *context)
{
    OP_LOGD("AsinV3Tiling", "Enter TilingForAsinV3");
    OP_CHECK_IF(context == nullptr,
        OP_LOGE(context, "Tiling context is null"),
        return ge::GRAPH_FAILED);

    OP_LOGD("AsinV3Tiling", "Enter new AsinV3Tiling");
    AsinV3Tiling asinV3Tiling(context);
    return asinV3Tiling.RunTiling();
}

ge::graphStatus TilingPrepareForAsinV3(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<AsinV3CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AsinV3).Tiling(TilingForAsinV3)
    .TilingParse<AsinV3CompileInfo>(TilingPrepareForAsinV3);

}  // namespace optiling
