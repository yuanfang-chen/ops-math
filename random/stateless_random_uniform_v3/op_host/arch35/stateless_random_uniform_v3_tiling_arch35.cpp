/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file satteless_random_uniform_v3_tiling_arch35.cpp
 * \brief
 */

#include "platform/platform_infos_def.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include  "../../../random_common/op_host/arch35/random_tiling_base.h"
#include "exe_graph/runtime/shape.h"
#include "op_host/tiling_base.h"
#include "stateless_random_uniform_v3_tiling_arch35.h"

using namespace ge;

namespace optiling {

static constexpr uint16_t INPUT_IDX_SHAPE = 0;
static constexpr uint16_t INPUT_IDX_KEY = 1;
static constexpr uint16_t INPUT_IDX_COUNTER = 2;
static constexpr uint16_t INPUT_IDX_ALG = 3;
static constexpr uint16_t INPUT_IDX_FROM = 4;
static constexpr uint16_t INPUT_IDX_TO = 5;
static constexpr uint16_t OUTPUT_IDX_Y = 0;
// israndom 是 OpDef 中第 2 个属性（dtype 为索引 0，israndom 为索引 1）
static constexpr uint32_t ATTR_IDX_ISRANDOM = 1;
static constexpr uint16_t CORE_ALIGN_SIZE = 512;

StatelessRandomUniformV3Tiling::StatelessRandomUniformV3Tiling(gert::TilingContext* ctx)
    : RandomTilingArch35(ctx, BuildOpConfig()) {}

ge::graphStatus StatelessRandomUniformV3Tiling::CalcOutputSize(gert::TilingContext* ctx, int64_t& shapeSize) {
    shapeSize = 1;
    auto outputShape = ctx->GetOutputShape(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, outputShape);
    auto shapeValue = outputShape->GetStorageShape();
    uint32_t shapeRank = shapeValue.GetDimNum();
    for (uint32_t idx = 0; idx < shapeRank; idx++) {
        shapeSize *= shapeValue.GetDim(idx);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus StatelessRandomUniformV3Tiling::FillKeyAndCounter(gert::TilingContext* ctx, uint32_t key[2], uint32_t counter[4]) {
    auto keyTensor = ctx->GetInputTensor(INPUT_IDX_KEY);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, keyTensor);
    const uint64_t* keyTemp = keyTensor->GetData<uint64_t>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx, keyTemp);

    auto counterTensor = ctx->GetInputTensor(INPUT_IDX_COUNTER);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, counterTensor);
    int64_t counterNum = static_cast<int64_t>(counterTensor->GetShapeSize());
    OP_CHECK_IF(counterNum < 2,
                OP_LOGE(ctx->GetNodeName(), "counter tensor elements number at least 2, but get %ld.", counterNum),
                return ge::GRAPH_FAILED);

    const uint64_t* counterVal = counterTensor->GetData<uint64_t>();
    OP_CHECK_NULL_WITH_CONTEXT(ctx, counterVal);
    std::vector<uint64_t> counterTemp = {0, 0};
    counterTemp[0] = counterVal[0];
    counterTemp[1] = counterVal[1];
    OP_LOGD(ctx->GetNodeName(), "key = %ld, counter value is [%lu, %lu]", key[0], counterVal[0], counterVal[1]);

    key[0] = static_cast<uint32_t>(keyTemp[0]);
    key[1] = static_cast<uint32_t>(keyTemp[0] >> 32);
    counter[0] = static_cast<uint32_t>(counterTemp[0]);
    counter[1] = static_cast<uint32_t>(counterTemp[0] >> 32);
    counter[2] = static_cast<uint32_t>(counterTemp[1]);
    counter[3] = static_cast<uint32_t>(counterTemp[1] >> 32);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus StatelessRandomUniformV3Tiling::CalcBufferNum(gert::TilingContext* ctx, int64_t& bufNum) {
    auto outputDesc = ctx->GetOutputDesc(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, outputDesc);
    auto outDtype = outputDesc->GetDataType();
    auto outputDtypeSize = ge::GetSizeByDataType(outDtype);
    auto coefVal = 1;
    if (outDtype == ge::DataType::DT_FLOAT16 || outDtype == ge::DataType::DT_BF16) {
        coefVal = 2;
    }
    bufNum = outputDtypeSize * (BUFFER_NUM + coefVal);
    return ge::GRAPH_SUCCESS;
}

OpTilingConfig StatelessRandomUniformV3Tiling::BuildOpConfig()
{
    OpTilingConfig config;

    config.inputCheckRules = {
        {0, {{ge::DT_INT32, ge::DT_INT64}, -1, {1}, nullptr}},
        {1, {{ge::DT_UINT64}, 1, {}, nullptr}},
        {2, {{ge::DT_UINT64}, -1, {}, nullptr}},
        {3, {{ge::DT_INT32}, 1, {}, nullptr}},
        {4, {{ge::DT_FLOAT}, 1, {}, nullptr}},
        {5, {{ge::DT_FLOAT}, 1, {}, nullptr}}
    };

    config.outputCheckRules = {
        {0, {{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT32,
              ge::DT_INT64, ge::DT_UINT32, ge::DT_UINT64}, -1, {1,2,3,4,5,6,7,8}, nullptr}}
    };

    config.getOutputSize = [](gert::TilingContext* ctx, int64_t& shapeSize) -> ge::graphStatus {
        return StatelessRandomUniformV3Tiling::CalcOutputSize(ctx, shapeSize);
    };

    config.getKeyAndCounter = [](gert::TilingContext* ctx, uint32_t key[2], uint32_t counter[4]) -> ge::graphStatus {
        return StatelessRandomUniformV3Tiling::FillKeyAndCounter(ctx, key, counter);
    };

    config.getBufferNum = [](gert::TilingContext* ctx, int64_t& bufNum) -> ge::graphStatus {
        return StatelessRandomUniformV3Tiling::CalcBufferNum(ctx, bufNum);
    };

    config.coreAlignSize = CORE_ALIGN_SIZE;
    config.isNeedSyncAll = true;

    return config;
}

ge::graphStatus StatelessRandomUniformV3Tiling::UniqueProcess()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const auto* israndomAttr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_ISRANDOM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, israndomAttr);
    tilingData_.israndom = static_cast<uint32_t>(*israndomAttr);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4StatelessRandomUniformV3Tiling(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessRandomUniformV3Tiling");
}

static ge::graphStatus TilingStatelessRandomUniformV3(gert::TilingContext* tilingContext)
{
    OP_LOGD(tilingContext, "Entering TilingStatelessRandomUniformV3");
    StatelessRandomUniformV3Tiling tilingObj(tilingContext);
    return tilingObj.DoTiling();
}

IMPL_OP_OPTILING(StatelessRandomUniformV3)
    .Tiling(TilingStatelessRandomUniformV3)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessRandomUniformV3Tiling)
    .TilingInputsDataDependency({INPUT_IDX_KEY, INPUT_IDX_COUNTER, INPUT_IDX_ALG});

} // namespace optiling