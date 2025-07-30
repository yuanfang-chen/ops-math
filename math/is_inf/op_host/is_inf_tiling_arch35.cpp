/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file is_inf_tiling_arch35.cpp
 * \brief
 */
#include "is_inf_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"
#include "register/tilingdata_base.h"
#include "../op_kernel/v35/is_inf_dag.h"

#include <iostream>

namespace optiling {
const int64_t ASCEND_WORKSPACE = 16777216; // 16M
const uint64_t TILING_KEY_FP16 = 101UL;
const uint64_t TILING_KEY_BF16 = 102UL;
const uint64_t TILING_KEY_FP32 = 103UL;

ge::graphStatus IsInfRegbaseTiling::CalcInputDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    this->inputDtype = inputDesc->GetDataType();
    OPS_ERR_IF(
        this->inputDtype != ge::DT_FLOAT16 && this->inputDtype != ge::DT_BF16 && this->inputDtype != ge::DT_FLOAT,
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(),
            "input x dtype [%s] not supported, only support [DT_FLOAT16, DT_BF16, DT_FLOAT]",
            ge::TypeUtils::DataTypeToSerialString(this->inputDtype).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsInfRegbaseTiling::CalcOutputDtype()
{
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();
    OPS_ERR_IF(
        this->outputDtype != ge::DT_BOOL,
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(), "output y dtype [%s] not supported, only support [DT_BOOL]",
            ge::TypeUtils::DataTypeToSerialString(this->outputDtype).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsInfRegbaseTiling::CheckShape()
{
    auto inputStorageShape = tilingContext->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputStorageShape);
    const gert::Shape& inputXShape = ops::EnsureNotScalar(inputStorageShape->GetStorageShape());

    auto outputStorageShape = tilingContext->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputStorageShape);
    const gert::Shape& outputYShape = ops::EnsureNotScalar(outputStorageShape->GetStorageShape());

    OPS_ERR_IF(
        inputXShape.GetDimNum() > 8,
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "input x dim num should be no more than 8"),
        return ge::GRAPH_FAILED);

    OPS_ERR_IF(
        inputXShape != outputYShape,
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "input x and output y shape not same"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsInfRegbaseTiling::SetTilingData()
{
    OPS_ERR_IF(
        tiling.GetDataSize() > tilingContext->GetRawTilingData()->GetCapacity(),
        OPS_REPORT_VECTOR_INNER_ERR(
            tilingContext, "tiling datasize: %zu is bigger than %zu", tiling.GetDataSize(),
            tilingContext->GetRawTilingData()->GetCapacity()),
        return ge::GRAPH_FAILED);

    tiling.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = static_cast<uint64_t>(ASCEND_WORKSPACE);

    if (this->inputDtype == ge::DT_FLOAT16) {
        tilingContext->SetTilingKey(TILING_KEY_FP16);
    } else if (this->inputDtype == ge::DT_BF16) {
        tilingContext->SetTilingKey(TILING_KEY_BF16);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        tilingContext->SetTilingKey(TILING_KEY_FP32);
    } else {
        OPS_LOG_E(
            tilingContext->GetNodeName(),
            "input x dtype [%s] not supported, only support [DT_FLOAT16, DT_BF16, DT_FLOAT]",
            ge::TypeUtils::DataTypeToSerialString(this->inputDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    tilingContext->SetBlockDim(tiling.baseTiling.get_blockNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsInfRegbaseTiling::RunTiling()
{
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    OPS_ERR_IF(
        CalcInputDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "get input dtype failed"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        CalcOutputDtype() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "get output dtype failed"),
        return ge::GRAPH_FAILED);
    OPS_ERR_IF(
        CheckShape() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "check shape failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (this->inputDtype == ge::DT_FLOAT16) {
        baseTilingResult = elewiseBaseTiling.DoTiling<IsInfOp::IsInfDAG<half>::OpDag>(tiling.baseTiling);
    } else if (this->inputDtype == ge::DT_BF16) {
        baseTilingResult = elewiseBaseTiling.DoTiling<IsInfOp::IsInfDAG<bfloat16_t>::OpDag>(tiling.baseTiling);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        baseTilingResult = elewiseBaseTiling.DoTiling<IsInfOp::IsInfDAG<float>::OpDag>(tiling.baseTiling);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(),
            "input x dtype [%s] not supported, only support [DT_FLOAT16, DT_BF16, DT_FLOAT]",
            ge::TypeUtils::DataTypeToSerialString(this->inputDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(
        baseTilingResult == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "elewiseBaseTiling failed"),
        return ge::GRAPH_FAILED);

    return SetTilingData();
}
} // namespace optiling