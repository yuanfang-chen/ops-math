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
 * \file real_tiling_arch35.cpp
 * \brief Real operator tiling implementation for arch35
 */
#include <iostream>

#include "real_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "../../op_kernel/arch35/real_dag.h"

using namespace ge;
using namespace RealNs;

namespace optiling {
constexpr uint64_t REAL_TILING_KEY_ELEMENTWISE_COMPLEX32 = 201;
constexpr uint64_t REAL_TILING_KEY_ELEMENTWISE_COMPLEX64 = 202;
constexpr uint64_t REAL_TILING_KEY_ELEMENTWISE_FLOAT16 = 203;
constexpr uint64_t REAL_TILING_KEY_ELEMENTWISE_FLOAT = 204;
constexpr uint64_t REAL_WORKSPACE_RESERVE_BYTE = 16777216;

ge::graphStatus RealTiling::SetTilingData()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = REAL_WORKSPACE_RESERVE_BYTE;

    // Set tiling key based on input dtype
    if (this->inputDtype == ge::DT_COMPLEX32) {
        tilingContext->SetTilingKey(REAL_TILING_KEY_ELEMENTWISE_COMPLEX32);
    } else if (this->inputDtype == ge::DT_COMPLEX64) {
        tilingContext->SetTilingKey(REAL_TILING_KEY_ELEMENTWISE_COMPLEX64);
    } else if (this->inputDtype == ge::DT_FLOAT16) {
        tilingContext->SetTilingKey(REAL_TILING_KEY_ELEMENTWISE_FLOAT16);
    } else {
        tilingContext->SetTilingKey(REAL_TILING_KEY_ELEMENTWISE_FLOAT);
    }

    tilingContext->SetBlockDim(tiling->baseTiling.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RealTiling::CalcOutputDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    this->inputDtype = inputDesc->GetDataType();

    auto outputDesc = tilingContext->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();

    // Validate dtype mapping for complex types
    if (this->inputDtype == ge::DT_COMPLEX64) {
        OP_CHECK_IF(this->outputDtype != ge::DT_FLOAT,
                    OP_LOGE(tilingContext, "Real op complex64 input must output float, check fail"),
                    return ge::GRAPH_FAILED);
    } else if (this->inputDtype == ge::DT_COMPLEX32) {
        OP_CHECK_IF(this->outputDtype != ge::DT_FLOAT16,
                    OP_LOGE(tilingContext, "Real op complex32 input must output float16, check fail"),
                    return ge::GRAPH_FAILED);
    } else if (this->inputDtype == ge::DT_FLOAT16) {
        OP_CHECK_IF(this->outputDtype != ge::DT_FLOAT16,
                    OP_LOGE(tilingContext, "Real op float16 input must output float16, check fail"),
                    return ge::GRAPH_FAILED);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        OP_CHECK_IF(this->outputDtype != ge::DT_FLOAT,
                    OP_LOGE(tilingContext, "Real op float input must output float, check fail"),
                    return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RealTiling::RunTiling()
{
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    OP_CHECK_IF(CalcOutputDtype() == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext, "get output dtype failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus res = ge::GRAPH_FAILED;
    tiling = tilingContext->GetTilingData<RealTilingData>();

    // Process based on input dtype
    if (this->inputDtype == ge::DT_COMPLEX32) {
        res = elewiseBaseTiling.DoTiling<RealDag<complex32, half>::OpDag>(tiling->baseTiling);
    } else if (this->inputDtype == ge::DT_COMPLEX64) {
        res = elewiseBaseTiling.DoTiling<RealDag<complex64, float>::OpDag>(tiling->baseTiling);
    } else if (this->inputDtype == ge::DT_FLOAT16) {
        res = elewiseBaseTiling.DoTiling<RealDag<half, half>::OpDag>(tiling->baseTiling);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        res = elewiseBaseTiling.DoTiling<RealDag<float, float>::OpDag>(tiling->baseTiling);
    } else {
        OP_LOGE(tilingContext, "data type check failed. ge type：%d", this->inputDtype);
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(res == ge::GRAPH_FAILED,
        OP_LOGE(tilingContext, "DoTiling failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus result = SetTilingData();
    return result;
}

static ge::graphStatus TilingForReal(gert::TilingContext *context)
{
    OP_LOGD("RealTiling", "Enter TilingForReal");
    OP_CHECK_IF(context == nullptr,
        OP_LOGE(context, "Tiling context is null"),
        return ge::GRAPH_FAILED);

    OP_LOGD("RealTiling", "Enter new RealTiling");
    RealTiling realTiling(context);
    return realTiling.RunTiling();
}

ge::graphStatus TilingPrepareForReal(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<RealCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Real).Tiling(TilingForReal)
    .TilingParse<RealCompileInfo>(TilingPrepareForReal);

}  // namespace optiling
