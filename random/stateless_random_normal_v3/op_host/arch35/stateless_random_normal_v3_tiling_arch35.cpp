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
 * \file satteless_random_normal_v3_tiling_arch35.cpp
 * \brief
 */

#include "platform/platform_infos_def.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/platform_util.h"
#include  "../../../random_common/op_host/arch35/random_tiling_base.h"
#include "exe_graph/runtime/shape.h"
#include "op_host/tiling_base.h"
#include "arch35/stateless_random_normal_v3_tiling_arch35.h"

using namespace ge;

namespace optiling {

static constexpr uint16_t INPUT_IDX_SHAPE = 0;
static constexpr uint16_t INPUT_IDX_KEY = 1;
static constexpr uint16_t INPUT_IDX_COUNTER = 2;
static constexpr uint16_t INPUT_IDX_FROM = 3;
static constexpr uint16_t INPUT_IDX_TO = 4;
static constexpr uint16_t OUTPUT_IDX_Y = 0;

// ========== 仅需配置校验规则+特定字段回调函数 ==========
OpTilingConfig RandomUniformV2Tiling::BuildOpConfig()
{
    OpTilingConfig config;
    config.inputCheckRules = {
        // 输入索引:  dtype列表，shapeSize，dim_num
        {0, {{ge::DT_INT32, ge::DT_INT64}, -1, {1}, nullptr}},  // shape
        {1, {{ge::DT_UINT64}, 1, {}, nullptr}}, // seed
        {4, {{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT32, ge::DT_UINT64}, 1, {}, nullptr}},   // from
        {5, {{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT32, ge::DT_UINT64}, 1, {}, nullptr}},  // to
    };

    config.outputCheckRules = {
        // 输出索引:  dtype列表，shapeSize，dim_num
        {0, {{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT32, ge::DT_INT64, ge::DT_UINT32, ge::DT_UINT64}, -1, {1,2,3,4,5,6,7,8}, nullptr}}
    };  // y

    // 获取output_size：输入0(shape)的shapeSize
    config.getOutputSize = [](gert::TilingContext* ctx, int64_t& shapeSize) -> ge::graphStatus {
        return RandomUtils::GetAndCheckOutputSize<0,0>(ctx, shapeSize);
    };

    // 获取key[2]：从attr1(seed) counter[4] attr(seed2)
    config.getKeyAndCounter = [](gert::TilingContext* ctx, uint32_t key[2], uint32_t counter[4]) -> ge::graphStatus {
        
        auto counterDesc = context_->GetInputDesc(INPUT_IDX_COUNTER);
        OP_CHECK_NULL_WITH_CONTEXT(context_, counterDesc);
        auto counterDtype = counterDesc->GetDataType();
        if (counterDtype != ge::DataType::DT_UINT64) {
            OP_LOGE(opName, "input counter Dtype should be uint64, but got [%d]", counterDtype);
            return ge::GRAPH_FAILED;
        }

        std::vector<uint64_t> countertemp = {0, 0};
        auto keyTensor = context_->GetInputTensor(INPUT_IDX_KEY);
        OP_CHECK_NULL_WITH_CONTEXT(context_, keyTensor);
        const uint64_t* keyTemp = keyTensor->GetData<uint64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, keyTemp);

        auto counterTensor = context_->GetInputTensor(INPUT_IDX_COUNTER);
        OP_CHECK_NULL_WITH_CONTEXT(context_, counterTensor);
        int64_t counterNum = static_cast<int64_t>(counterTensor->GetShapeSize());
        OP_CHECK_IF(
            counterNum < GetCounterSize(Algorithm(alg_)),
            OP_LOGE(
                opName, "counter tensor elements number at least %ld, but get %ld.", GetCounterSize(Algorithm(alg_)),
                counterNum),
            return ge::GRAPH_FAILED);
        const uint64_t* counterVal = counterTensor->GetData<uint64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, counterVal);
        counterTemp[0] = counterVal[0];
        counterTemp[1] = counterVal[1];
        OP_LOGD(opName, "key = %ld, counter value is [%lu, %lu]", key[0], counterVal[0], counterVal[1]);

        key[0] = static_cast<uint32_t>(keyTemp);
        key[1] = static_cast<uint32_t>(keyTemp >> 32);
        GetCounterFromMem(counter);
        counter[0] = static_cast<uint32_t>(counterTemp[0]);
        counter[1] = static_cast<uint32_t>(counterTemp[0] >> 32);
        counter[2] = static_cast<uint32_t>(counterTemp[1]);
        counter[3] = static_cast<uint32_t>(counterTemp[1] >> 32);
        return ge::GRAPH_SUCCESS;

    };

    config.getBufferNum = [](gert::TilingContext* ctx, int64_t& bufNum) -> ge::graphStatus {
        auto outputDesc = ctx->GetOutputDesc(OUTPUT_IDX_Y);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, outputDesc);
        auto outDtype = outDesc->GetDataType();
        auto outputDtypeSize = ge::GetSizeByDataType(outDtype);
        static constexpr uint32_t BUFFER_NUM = 2;
        auto coefVal = 1;
        if (outDtype == ge::DataType::DT_FLOAT16 || outDtype == ge::DataType::DT_BF16) {
            coefVal = 2;
        }
        bufNum = outputDtypeSize * (BUFFER_NUM + coefVal);
        return ge::GRAPH_SUCCESS;
    };

    config.coreAlignSize = CORE_ALIGN_SIZE;
    config.isNeedSyncAll = true;
    return config;
}


StatelessRandomUniformV3Tiling::StatelessRandomUniformV3Tiling(gert::TilingContext* ctx) : RandomTilingArch35(ctx, BuildOpConfig()){}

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
    .TilingInputsDataDependency({0});

} // namespace optiling