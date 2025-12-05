/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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
 * \file neg_regbase_optiling.cc
 * \brief
 */

#include "neg_tiling_arch35.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

#include <iostream>
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "error/ops_error.h"
#include "math/neg/op_kernel/arch35/neg_dag.h"
#include "math/neg/op_kernel/arch35/neg_struct.h"
#include "op_common/log/log.h"

using namespace ge;
using namespace NegOp;

namespace optiling {
class NegTiling
{
public:
    explicit NegTiling(gert::TilingContext* context) : tilingContext(context){};
    ge::graphStatus RunTiling();
    ge::graphStatus SetTilingData();
    NegTilingData tiling;

protected:
    ge::graphStatus CalcOutputDtype();
    ge::graphStatus CheckOutputDtype();
    ge::graphStatus CheckOutputShape();

private:
    ge::DataType outputDtype;
    uint32_t blockDim = 0;
    int64_t outputSize = 0;
    gert::TilingContext* tilingContext;
    int64_t tilingKey = 0;
};

ge::graphStatus NegTiling::CalcOutputDtype()
{
    auto outputDesc = tilingContext->GetOutputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NegTiling::CheckOutputDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    OP_CHECK_IF(
        this->outputDtype != inputDesc->GetDataType(),
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(), "Input data type [%s] is not same as output's [%s]",
            ge::TypeUtils::DataTypeToSerialString(inputDesc->GetDataType()).c_str(),
            ge::TypeUtils::DataTypeToSerialString(this->outputDtype).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NegTiling::CheckOutputShape()
{
    const auto inputDsc = tilingContext->GetInputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDsc);
    const auto outputDsc = tilingContext->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDsc);
    // get storage shape
    gert::Shape inputShape = inputDsc->GetStorageShape();
    gert::Shape outputShape = outputDsc->GetStorageShape();
    // check the input shape and output shape are the same
    OP_CHECK_IF(
        (inputShape != outputShape),
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(),
            "The shape of inputShape(%s) is not equal to the shape of outputShape(%s), please check.",
            ge::Shape2String(inputShape).c_str(), ge::Shape2String(outputShape).c_str()),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus NegTiling::RunTiling()
{
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    // 获取tiling计算所需的参数
    ge::graphStatus status = CalcOutputDtype();
    OP_CHECK_IF(
        status != ge::GRAPH_SUCCESS, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "Get output dtype failed"),
        return ge::GRAPH_FAILED);
    status = CheckOutputDtype();
    OP_CHECK_IF(
        status != ge::GRAPH_SUCCESS, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "CheckOutputDtype failed"),
        return ge::GRAPH_FAILED);
    status = CheckOutputShape();
    OP_CHECK_IF(
        status != ge::GRAPH_SUCCESS, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "CheckOutputShape failed"),
        return ge::GRAPH_FAILED);

    uint64_t scheMode = tiling.baseTiling.get_scheMode();
    if (this->outputDtype == ge::DT_FLOAT16) {
        status = elewiseBaseTiling.DoTiling<NegDag::NegNoCast<half>::OpDag>(tiling.baseTiling);
        tilingKey = GET_TPL_TILING_KEY(scheMode, NEG_TPL_FP16);
    } else if (this->outputDtype == ge::DT_BF16) {
        status = elewiseBaseTiling.DoTiling<NegDag::NegNeedCast<bfloat16_t>::OpDag>(tiling.baseTiling);
        tilingKey = GET_TPL_TILING_KEY(scheMode, NEG_TPL_BF16);
    } else if (this->outputDtype == ge::DT_FLOAT) {
        status = elewiseBaseTiling.DoTiling<NegDag::NegNoCast<float>::OpDag>(tiling.baseTiling);
        tilingKey = GET_TPL_TILING_KEY(scheMode, NEG_TPL_FP32);
    } else if (this->outputDtype == ge::DT_INT32) {
        status = elewiseBaseTiling.DoTiling<NegDag::NegNoCast<int32_t>::OpDag>(tiling.baseTiling);
        tilingKey = GET_TPL_TILING_KEY(scheMode, NEG_TPL_INT32);
    } else if (this->outputDtype == ge::DT_INT8) {
        status = elewiseBaseTiling.DoTiling<NegDag::NegNoCast<int8_t>::OpDag>(tiling.baseTiling);
        tilingKey = GET_TPL_TILING_KEY(scheMode, NEG_TPL_INT8);
    } else if (this->outputDtype == ge::DT_INT64) {
        status = elewiseBaseTiling.DoTiling<NegDag::NegNoCast<int64_t>::OpDag>(tiling.baseTiling);
        tilingKey = GET_TPL_TILING_KEY(scheMode, NEG_TPL_INT64);
    } else {
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(), "y data type only support fp16, bf16, fp32, int32, int8, int64, currently is %s.",
            ge::TypeUtils::DataTypeToSerialString(this->outputDtype).c_str());
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(
        status != ge::GRAPH_SUCCESS, OPS_REPORT_VECTOR_INNER_ERR(tilingContext, "ElewiseBaseTiling do tiling failed."),
        return ge::GRAPH_FAILED);

    return SetTilingData();
}

ge::graphStatus NegTiling::SetTilingData() {
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(tiling.baseTiling.get_blockNum());
    auto rawTilingData = tilingContext->GetRawTilingData();
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, rawTilingData);
    OP_CHECK_IF(
        tiling.GetDataSize() > rawTilingData->GetCapacity(),
        VECTOR_INNER_ERR_REPORT_TILIING(
            tilingContext->GetNodeName(), "Actual tiling data size %zu > context tiling data size %zu", tiling.GetDataSize(),
            rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    size_t usrWorkspaceSize = 0;
    size_t sysWorkspaceSize = static_cast<size_t>(16 * 1024 * 1024);
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = sysWorkspaceSize + usrWorkspaceSize;
    OPS_LOG_D(tilingContext->GetNodeName(), "END Neg AscendC Tiling \n");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingFuncNeg(gert::TilingContext* tilingContext)
{
    auto compileInfo = reinterpret_cast<const ElewiseCompileInfo*>(tilingContext->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);
    // 走新的模板tiling
    if (compileInfo->isAscendC) {
        OPS_LOG_D(tilingContext->GetNodeName(), "START Neg AscendC Tiling \n");
        NegTiling NegTiling(tilingContext);
        return NegTiling.RunTiling();
    }
    return ElewiseDSLTiling(tilingContext, compileInfo);
}

static ge::graphStatus TilingFuncNeg(gert::TilingContext* tilingContext)
{
    auto compileInfo = reinterpret_cast<const NegCompileInfo*>(tilingContext->GetCompileInfo());
    OPS_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);
    NegTiling tiling(tilingContext);
    return tiling.DoTiling();
}


ge::graphStatus TilingPrepareForNeg([[maybe_unused]]gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareFor(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<LerpCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
        compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
        return ge::GRAPH_SUCCESS;
}


IMPL_OP_OPTILING(Neg).Tiling(TilingFuncNeg).TilingParse<ElewiseCompileInfo>(TilingPrepareForNeg);

} // namespace optiling
