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
 * \file signbit_tiling_arch35.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_util.h"
#include "atvoss/elewise/elewise_tiling.h"
#include "math/signbit/op_kernel/arch35/signbit_float_dag.h"
#include "math/signbit/op_kernel/arch35/signbit_integral_dag.h"
#include "math/signbit/op_kernel/arch35/signbit_tiling_struct.h"
#include "signbit_tiling_arch35.h"

using namespace ge;
using namespace SignbitOp;

namespace optiling {
const size_t SYS_WORKSPACE_SIZE = 16777216;

const std::vector<ge::DataType> DTYPE_LIST = {ge::DT_BF16,  ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT8,
                                                        ge::DT_UINT8, ge::DT_INT32,   ge::DT_INT64, ge::DT_UINT64,
                                                        ge::DT_BOOL,  ge::DT_DOUBLE};
constexpr static uint64_t SIGNBIT_COMMON_TILING_PRIORITY = 0;

class SignbitTiling {
public:
    explicit SignbitTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling();

protected:
    ge::graphStatus CheckDtype();
    ge::graphStatus CheckShape() const;

private:
    ge::DataType inputDtype;
    gert::TilingContext* tilingContext;
};
ge::graphStatus SignbitTiling::CheckDtype()
{
   auto inputDesc = tilingContext->GetInputDesc(0);
   OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
   this->inputDtype = inputDesc->GetDataType();
   OP_CHECK_IF(
        std::find(DTYPE_LIST.begin(), DTYPE_LIST.end(), inputDtype) == DTYPE_LIST.end(),
        OP_LOGE(
            tilingContext->GetNodeName(),
            "input1's dtype must be bf16/fp16/fp32/int8/uint8/int32/int64/uint64/bool/double,but: %s",
            ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str()),
        return ge::GRAPH_FAILED);
   return ge::GRAPH_SUCCESS;
}

ge::graphStatus SignbitTiling::CheckShape() const
{
   return ge::GRAPH_SUCCESS;
}

ge::graphStatus SignbitTiling::RunTiling()
{
    OP_LOGD(tilingContext->GetNodeName(), "SignbitTiling RunTiling enter.");
    ElewiseBaseTiling eleBaseTiling(tilingContext);
    OP_CHECK_IF(
        CheckDtype() == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "check dtype failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        CheckShape() == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "check shape failed"), return ge::GRAPH_FAILED);

    auto tiling = tilingContext->GetTilingData<EleBaseTilingDataV2>();
    OP_CHECK_IF(
        (tiling == nullptr), OP_LOGE(tilingContext->GetNodeName(), "Get AssignAddTiling from GE context failed"),
        return ge::GRAPH_FAILED);

    ge::graphStatus ret = ge::GRAPH_FAILED;
    if (inputDtype == ge::DT_INT64) {
        ret = eleBaseTiling.DoTiling<SignbitIntegralOp::SignbitIntegralCompute<int64_t>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_UINT64) {
        ret = eleBaseTiling.DoTiling<SignbitIntegralOp::SignbitIntegralCompute<uint64_t>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_INT32) {
        ret = eleBaseTiling.DoTiling<SignbitIntegralOp::SignbitIntegralCompute<int32_t>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_FLOAT) {
        ret = eleBaseTiling.DoTiling<SignbitFloatOp::SignbitFloatCompute<float>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_BF16 || inputDtype == ge::DT_FLOAT16) {
        ret = eleBaseTiling.DoTiling<SignbitFloatOp::SignbitFloatCompute<half>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_UINT8) {
        ret = eleBaseTiling.DoTiling<SignbitIntegralOp::SignbitIntegralCompute<uint8_t>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_INT8 || inputDtype == ge::DT_BOOL) {
        ret = eleBaseTiling.DoTiling<SignbitIntegralOp::SignbitIntegralCompute<int8_t>::OpDag>(*tiling);
    } else if (inputDtype == ge::DT_DOUBLE) {
        ret = eleBaseTiling.DoTiling<SignbitFloatOp::SignbitFloatCompute<double>::OpDag>(*tiling);
    } else {
        OP_LOGE(
            tilingContext->GetNodeName(),
            "input dtype is only support uint64, int64, int32, float16, bf16, float, uint8, int8, bool, double!");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(ret == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "elewiseBaseTiling failed"), return ge::GRAPH_FAILED);

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = SYS_WORKSPACE_SIZE;

    uint64_t dType = TPL_DTYPE_BASE;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(tiling->scheMode), dType);
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(tiling->blockNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4Signbit(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4Signbit rt2.0 is running.");
    auto compileInfo = reinterpret_cast<const SignbitCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    SignbitTiling SignbitTiling(context);
    return SignbitTiling.RunTiling();
}

static ge::graphStatus TilingPrepareForSignbit(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<SignbitCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(Signbit).Tiling(Tiling4Signbit).TilingParse<SignbitCompileInfo>(TilingPrepareForSignbit);

REGISTER_OPS_TILING_TEMPLATE(Signbit, SignbitTiling, SIGNBIT_COMMON_TILING_PRIORITY);
} // namespace optiling