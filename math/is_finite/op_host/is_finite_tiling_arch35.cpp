/* *
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

/* !
 * \file is_finite_optiling_arch35.cpp
 * \brief
 */

#include <graph/utils/type_utils.h>
#include "is_finite_tiling_arch35.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "ops_error.h"
#include "shape_utils.h"
#include "register/tilingdata_base.h"
#include "../op_kernel/arch35/is_finite_dag.h"
#include "../op_kernel/arch35/is_finite_struct.h"

#include <iostream>

using namespace IsFiniteOp;

namespace optiling {
ge::graphStatus IsFiniteRegbaseTiling::CalcInputDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    this->inputDtype = inputDesc->GetDataType();
    OPS_ERR_IF(this->inputDtype != ge::DT_BF16 && this->inputDtype != ge::DT_FLOAT16 &&
               this->inputDtype != ge::DT_FLOAT,
               VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(),
                                               "Input x dtype not supported, only support [DT_FLOAT, DT_FLOAT16, DT_BF16], "
                                               "got %s", ge::TypeUtils::DataTypeToSerialString(this->inputDtype).c_str()),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsFiniteRegbaseTiling::CalcOutputDtype()
{
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();
    OPS_ERR_IF(this->outputDtype != ge::DT_BOOL,
               VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(),
                                               "Output y dtype not supported, only support [DT_BOOL], got %s",
                                               ge::TypeUtils::DataTypeToSerialString(this->outputDtype).c_str()),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsFiniteRegbaseTiling::CheckShape()
{
    auto inputStorageShape = tilingContext->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputStorageShape);
    const gert::Shape& inputXShape = ops::EnsureNotScalar(inputStorageShape->GetStorageShape());

    auto outputStorageShape = tilingContext->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputStorageShape);
    const gert::Shape& outputYShape = ops::EnsureNotScalar(outputStorageShape->GetStorageShape());

    OPS_ERR_IF(inputXShape != outputYShape,
               VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(), "Input x and output y shape not the same"),
               return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsFiniteRegbaseTiling::SetTilingData()
{
    OPS_ERR_IF(tiling.GetDataSize() > tilingContext->GetRawTilingData()->GetCapacity(),
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "Tiling datasize: %zu is bigger than %zu",
                                           tiling.GetDataSize(), tilingContext->GetRawTilingData()->GetCapacity()),
               return ge::GRAPH_FAILED);

    tiling.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(),
                        tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = static_cast<uint64_t>(ASCEND_WORKSPACE);

    const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_EXTRA, (uint64_t)tiling.baseTiling.get_scheMode(), dType);
    OP_LOGD(tilingContext->GetNodeName(), "[TilingData] : tilingKey=%lu", tilingKey);
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(tiling.baseTiling.get_blockNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus IsFiniteRegbaseTiling::RunTiling()
{
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    OPS_ERR_IF(CalcInputDtype() == ge::GRAPH_FAILED,
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "Get input dtype failed"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(CalcOutputDtype() == ge::GRAPH_FAILED,
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "Get output dtype failed"), return ge::GRAPH_FAILED);
    OPS_ERR_IF(CheckShape() == ge::GRAPH_FAILED, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "Check shape failed"),
               return ge::GRAPH_FAILED);

    ge::graphStatus baseTilingResult = ge::GRAPH_FAILED;
    if (this->inputDtype == ge::DT_FLOAT16) {
        dType = TPL_FP16;
        baseTilingResult = elewiseBaseTiling.DoTiling<IsFiniteDag<half>::OpDag>(tiling.baseTiling, ASCEND_API_BUFFER);
    } else if (this->inputDtype == ge::DT_BF16) {
        dType = TPL_BF16;
        baseTilingResult = elewiseBaseTiling.DoTiling<IsFiniteDag<bfloat16_t>::OpDag>(tiling.baseTiling, ASCEND_API_BUFFER);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        dType = TPL_FP32;
        baseTilingResult = elewiseBaseTiling.DoTiling<IsFiniteDag<float>::OpDag>(tiling.baseTiling, ASCEND_API_BUFFER);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(tilingContext->GetNodeName(),
                                        "Input x dtype not supported, only support [DT_FLOAT, DT_FLOAT16, DT_BF16], "
                                        "got %s", ge::TypeUtils::DataTypeToSerialString(this->inputDtype).c_str());
        return ge::GRAPH_FAILED;
    }
    OPS_ERR_IF(baseTilingResult == ge::GRAPH_FAILED,
               OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "ElewiseBaseTiling failed"), return ge::GRAPH_FAILED);

    return SetTilingData();
}

}  // namespace optiling