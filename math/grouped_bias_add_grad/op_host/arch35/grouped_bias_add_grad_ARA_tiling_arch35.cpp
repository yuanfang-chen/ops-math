/**

Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
*/
/*!

\file grouped_bias_add_grad_ARA_tiling.cpp
\brief
*/
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "util/math_util.h"

#include "math/grouped_bias_add_grad/op_kernel/arch35/grouped_bias_add_grad_dag.h"
#include "math/grouped_bias_add_grad/op_kernel/arch35/grouped_bias_add_grad_struct.h"
#include "math/grouped_bias_add_grad/op_kernel/arch35/grouped_bias_add_grad_tilingkey.h"
#include "grouped_bias_add_grad_ARA_tiling_arch35.h"

namespace optiling {

using namespace Ops::Base;

static ge::graphStatus convertCompileInfo(
    const GroupedBiasAddGradCompileInfoArch35* compileInfo, ReduceOpCompileInfo* reduceCompileInfo,
    gert::TilingContext* context)
{
    reduceCompileInfo->cacheLineSize = static_cast<uint64_t>(compileInfo->clSize);
    reduceCompileInfo->ubBlockSize = static_cast<uint64_t>(compileInfo->blockSize);
    reduceCompileInfo->vRegSize = static_cast<uint64_t>(compileInfo->vRegSize);
    reduceCompileInfo->vectorCoreNum = static_cast<uint64_t>(compileInfo->coreNum);

    uint64_t ubSize = static_cast<uint64_t>(compileInfo->ubSize);
    OP_CHECK_IF(
        ubSize <= static_cast<uint64_t>(CACHE_BUF_SIZE),
        OP_LOGE(context, "ReduceOp GetHardwareInfo Failed, ubSize:%lu, at least:%lu.", ubSize, CACHE_BUF_SIZE),
        return ge::GRAPH_FAILED);
    reduceCompileInfo->ubSize = ubSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus DoTiling(
    gert::TilingContext* context, const ReduceOpCompileInfo* compileInfo, ReduceOpInputParam& opInput,
    ReduceTilingKey& key)
{
    ge::graphStatus status = ge::GRAPH_FAILED;
    ReduceOpTilingData reduceTiling;

    if (opInput.inputDtype == ge::DT_FLOAT) {
        status = Tiling4ReduceOp<GBAGradTPL::GBAGDag<float>::OpDag>(context, opInput, key, compileInfo, &reduceTiling);
    } else if (opInput.inputDtype == ge::DT_FLOAT16) {
        status = Tiling4ReduceOp<GBAGradTPL::GBAGDag<half>::OpDag>(context, opInput, key, compileInfo, &reduceTiling);
    } else {
        status =
            Tiling4ReduceOp<GBAGradTPL::GBAGDag<bfloat16_t>::OpDag>(context, opInput, key, compileInfo, &reduceTiling);
    }
    OP_CHECK_IF(
        (status == ge::GRAPH_FAILED),
        OP_LOGE(context, "ReduceOp Tiling failed, dtype shoude be in (int8/uint8/bfloat16/float16/float/int32/int64)"),
        return ge::GRAPH_FAILED);

    // set Tiling data
    GroupedBiasAddGradARATilingData* tiling = context->GetTilingData<GroupedBiasAddGradARATilingData>();
    tiling->reduceTiling = reduceTiling;

    return status;
}

static ge::graphStatus GetRIGinputParam(gert::TilingContext* context, ReduceOpInputParam& opInput)
{
    // get x_grad output
    auto gradYInputShapePtr = context->GetInputShape(GRAD_Y_INPUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradYInputShapePtr);
    auto gradYInputShape = gradYInputShapePtr->GetStorageShape();
    int32_t gradYDimNum_ = gradYInputShape.GetDimNum();
    OP_CHECK_IF(gradYDimNum_ != ARA_DIM_NUM, OP_LOGE(context, "ARA gradYDimNum_ no equal 3"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        (ReduceOpTmpl::GetInputDtype(context, GRAD_Y_INPUT_IDX, opInput.inputDtype) == ge::GRAPH_FAILED),
        OP_LOGE(context, "ReduceOp get x input dtype failed"), return ge::GRAPH_FAILED);

    opInput.axes.resize(1);
    opInput.axes[0] = 1;
    opInput.shape.resize(ARA_DIM_NUM);
    opInput.shape[0] = gradYInputShape.GetDim(0);
    opInput.shape[1] = gradYInputShape.GetDim(1);
    opInput.shape[ARA_DIM_NUM - 1] = gradYInputShape.GetDim(ARA_DIM_NUM - 1);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4GroupedBiasAddGradARA(
    gert::TilingContext* context, const GroupedBiasAddGradCompileInfoArch35* compileInfo)
{
    OP_LOGI(context, "entering Tiling4GroupedBiasAddGradARA");

    ReduceOpCompileInfo reduceCompileInfo;
    OP_CHECK_IF(
        (convertCompileInfo(compileInfo, &reduceCompileInfo, context) == ge::GRAPH_FAILED),
        OP_LOGE(context, "convert compile info Failed for Reduce template"), return ge::GRAPH_FAILED);

    ReduceOpInputParam opInput;
    OP_CHECK_IF(
        (GetRIGinputParam(context, opInput) == ge::GRAPH_FAILED), OP_LOGE(context, "ReduceOp get x input param failed"),
        return ge::GRAPH_FAILED);

    groupedBiasAddGradARATilingKey key;
    OP_CHECK_IF(
        (DoTiling(context, &reduceCompileInfo, opInput, key.ReduceTiling) == ge::GRAPH_FAILED),
        OP_LOGE(context, "DoTiling Failed"), return ge::GRAPH_FAILED);

    key.templateNum = GroupedBiasAddGradTilingModeArch35::IS_REDUCE_T;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(
        key.ReduceTiling.patternID, key.ReduceTiling.loopARCount, key.ReduceTiling.loopInnerARCount,
        static_cast<uint32_t>(key.templateNum));
    OP_LOGI(
        context, "patternID:%u, loopARACount:%u, loopInnerARACount:%u, Tiling Key is:%lu", key.ReduceTiling.patternID,
        key.ReduceTiling.loopARCount, key.ReduceTiling.loopInnerARCount, tilingKey);
    context->SetTilingKey(tilingKey);

    OP_LOGI(context, "leaving Tiling4GBAG_ARA");
    return ge::GRAPH_SUCCESS;
}

bool IsGroupedBiasAddGradARA(const gert::TilingContext* context)
{
    auto groupIdxInputShapePtr = context->GetOptionalInputShape(GROUP_IDX_INPUT_IDX);
    if (groupIdxInputShapePtr == nullptr) {
        return true;
    } else {
        return false;
    }
}

} // namespace optiling