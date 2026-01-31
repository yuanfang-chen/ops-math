/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
 * the software repository for the full text of the License.
 */

/*!
 * \file tanh_custom_optiling.cc
 * \brief
 */
#include "tanh_custom_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"
#include "register/tilingdata_base.h"
#include "../../op_kernel/arch35/tanh_custom_dag.h"
#include "../../op_kernel/arch35/tanh_custom_struct.h"

#include <iostream>

namespace optiling
{
const int64_t ASCEND_WORKSPACE = 16 * 1024 * 1024;

ge::graphStatus TanhCustomTiling::SetTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "TanhCustomTiling SetTilingData enter.");
    OPS_ERR_IF(tiling.GetDataSize() > tilingContext->GetRawTilingData()->GetCapacity(),
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "tiling datasize: %zu is bigger than %zu",
                                           tiling.GetDataSize(), tilingContext->GetRawTilingData()->GetCapacity()),
               return ge::GRAPH_FAILED);

    tiling.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = ASCEND_WORKSPACE;

    const uint64_t tilingKey = GET_TPL_TILING_KEY((uint64_t)tiling.baseTiling.get_scheMode(), dType);
    OP_LOGD(tilingContext->GetNodeName(), "[TilingData] : tilingKey=%lu", tilingKey);
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(tiling.baseTiling.get_blockNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TanhCustomTiling::CalcInputDtype()
{
    OP_LOGD(tilingContext->GetNodeName(), "TanhCustomTiling CalcInputDtype enter.");
    auto inputDesc = tilingContext->GetInputDesc(0);
    OPS_LOG_E_IF_NULL(tilingContext, inputDesc, return ge::GRAPH_FAILED);
    this->inputDtype = inputDesc->GetDataType();
    OPS_ERR_IF(
        this->inputDtype != ge::DT_FLOAT16 && this->inputDtype != ge::DT_BF16 && this->inputDtype != ge::DT_FLOAT,
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "input x dtype not support"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TanhCustomTiling::CheckShape()
{
    OP_LOGD(tilingContext->GetNodeName(), "TanhCustomTiling CheckShape enter.");
    auto inputStorageShape = tilingContext->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputStorageShape);
    const gert::Shape& inputYShape = ops::EnsureNotScalar(inputStorageShape->GetStorageShape());

    auto outputStorageShape = tilingContext->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputStorageShape);
    const gert::Shape& outputZShape = ops::EnsureNotScalar(outputStorageShape->GetStorageShape());

    OPS_ERR_IF(inputYShape != outputZShape,
               VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "input x and output y shape not same"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TanhCustomTiling::CalcOutputDtype()
{
    OP_LOGD(tilingContext->GetNodeName(), "TanhCustomTiling CalcOutputDtype enter.");
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OPS_LOG_E_IF_NULL(tilingContext, outputDesc, return ge::GRAPH_FAILED);
    this->outputDtype = outputDesc->GetDataType();
    OPS_ERR_IF(this->outputDtype != this->inputDtype,
               VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "output y dtype not same as input x"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TanhCustomTiling::RunTiling()
{
    OP_LOGD(tilingContext->GetNodeName(), "TanhCustomTiling RunTiling enter.");
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    OPS_ERR_IF(CalcInputDtype() == ge::GRAPH_FAILED,
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "get input dtype failed"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(CalcOutputDtype() == ge::GRAPH_FAILED,
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "get output dtype failed"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(CheckShape() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "check shape failed"),
               return ge::GRAPH_FAILED);

    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (this->outputDtype == ge::DT_FLOAT16) {
        dType = TPL_FP16;
        baseTilingResult = elewiseBaseTiling.DoTiling<TanhDAG<half>::OpDag>(tiling.baseTiling);
    } else if (this->outputDtype == ge::DT_BF16) {
        dType = TPL_BF16;
        baseTilingResult = elewiseBaseTiling.DoTiling<TanhDAG<bfloat16_t>::OpDag>(tiling.baseTiling);
    } else if (this->outputDtype == ge::DT_FLOAT) {
        dType = TPL_FP32;
        baseTilingResult = elewiseBaseTiling.DoTiling<TanhDAG<float>::OpDag>(tiling.baseTiling);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "output dtype not support");
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(baseTilingResult == ge::GRAPH_FAILED,
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "elewiseBaseTiling failed"), return ge::GRAPH_FAILED);

    return SetTilingData();
}

static ge::graphStatus Tiling4TanhCustom(gert::TilingContext* tilingContextGen)
{
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4TanhCustom rt2.0 is running.");
    auto compileInfo = reinterpret_cast<const ElewiseCompileInfo*>(tilingContextGen->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContextGen, compileInfo);
    if (compileInfo->isAscendC) {
        TanhCustomTiling baseOpTiling(tilingContextGen);
        return baseOpTiling.RunTiling();
    }
    return ElewiseDSLTiling(tilingContextGen, compileInfo);
}

IMPL_OP_OPTILING(Tanh).Tiling(Tiling4TanhCustom).TilingParse<ElewiseCompileInfo>(TilingPrepareForElewise);
}  // namespace optiling