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
#include "stateless_random_normal_v3_tiling_arch35.h"

using namespace ge;

namespace optiling {

static constexpr uint16_t INPUT_IDX_SHAPE = 0;
static constexpr uint16_t INPUT_IDX_KEY = 1;
static constexpr uint16_t INPUT_IDX_COUNTER = 2;
static constexpr uint16_t INPUT_IDX_ALG = 3;
static constexpr uint16_t INPUT_IDX_MEAN = 4;
static constexpr uint16_t INPUT_IDX_STDEV = 5;
static constexpr uint16_t OUTPUT_IDX_Y = 0;
static constexpr uint16_t CORE_ALIGN_SIZE = 512;
static constexpr uint32_t MEAN_SCALAR_FLAG = 1;
static constexpr uint32_t STDEV_SCALAR_FLAG = 2;
// ========== 仅需配置校验规则+特定字段回调函数 ==========
OpTilingConfig StatelessRandomNormalV3Tiling::BuildOpConfig()
{
    OpTilingConfig config;
    config.inputCheckRules = {
            // 输入索引:  dtype列表，shapeSize，dim_num
            {0, {{ge::DT_INT32, ge::DT_INT64}, -1, {1}, nullptr}},  // shape
            {1, {{ge::DT_UINT64}, 1, {}, nullptr}}, // key
            {2, {{ge::DT_UINT64}, -1, {}, nullptr}}, // counter
            {3, {{ge::DT_INT32}, 1, {}, nullptr}}, // alg
            {4, {{ge::DT_FLOAT}, -1, {}, nullptr}},   // mean (scalar or tensor)
            {5, {{ge::DT_FLOAT}, -1, {}, nullptr}},  // stdev (scalar or tensor)
        };
    config.outputCheckRules = {
        // 输出索引:  dtype列表，shapeSize，dim_num
        {0, {{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16}, -1, {1,2,3,4,5,6,7,8}, nullptr}}
    };  // y

    // 获取output_size：从输出shape获取
    config.getOutputSize = [](gert::TilingContext* ctx, int64_t& shapeSize) -> ge::graphStatus {
        shapeSize = 1;
        auto outputShape = ctx->GetOutputShape(OUTPUT_IDX_Y);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, outputShape);
        auto shapeValue = outputShape->GetStorageShape();
        uint32_t shapeRank = shapeValue.GetDimNum();
        for (uint32_t idx = 0; idx < shapeRank; idx++) {
            shapeSize *= shapeValue.GetDim(idx);
        }
        return ge::GRAPH_SUCCESS;
    };

    // 获取key[2]：从attr1(seed) counter[4] attr(seed2)
    config.getKeyAndCounter = [](gert::TilingContext* ctx, uint32_t key[2], uint32_t counter[4]) -> ge::graphStatus {

        auto keyTensor = ctx->GetInputTensor(INPUT_IDX_KEY);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, keyTensor);
        const uint64_t* keyTemp = keyTensor->GetData<uint64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx, keyTemp);

        auto counterTensor = ctx->GetInputTensor(INPUT_IDX_COUNTER);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, counterTensor);
        int64_t counterNum = static_cast<int64_t>(counterTensor->GetShapeSize());
        OP_CHECK_IF(counterNum < 2, OP_LOGE(ctx->GetNodeName(), "counter tensor elements number at least 2, but get %ld.",
            counterNum),return ge::GRAPH_FAILED);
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

    };

    // 根据 mean/stdev 是否为 Tensor 动态计算 UB buffer 数量
    // 基础 5 个 buffer: philoxQueBuf_ + philoxQueBufY_ + uniformResult_ + outQue_(slot0) + outQue_(slot1)
    // Tensor 场景下需要额外的独立 buffer 用于 CopyIn mean/stdev 数据
    config.getBufferNum = [](gert::TilingContext* ctx, int64_t& bufNum) -> ge::graphStatus {
        auto outputDesc = ctx->GetOutputDesc(OUTPUT_IDX_Y);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, outputDesc);
        static constexpr uint32_t BASE_SPLIT_UB_NUM = 5;
        uint32_t extraBufNum = 0;

        auto meanTensor = ctx->GetInputTensor(INPUT_IDX_MEAN);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, meanTensor);
        if (meanTensor->GetShapeSize() > 1) {
            extraBufNum++;  // mean 为 Tensor，需要额外 1 个 float buffer
        }

        auto stdevTensor = ctx->GetInputTensor(INPUT_IDX_STDEV);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, stdevTensor);
        if (stdevTensor->GetShapeSize() > 1) {
            extraBufNum++;  // stdev 为 Tensor，需要额外 1 个 float buffer
        }

        bufNum = sizeof(float) * (BASE_SPLIT_UB_NUM + extraBufNum);
        return ge::GRAPH_SUCCESS;
    };

    config.coreAlignSize = CORE_ALIGN_SIZE;
    config.isNeedSyncAll = true;
    return config;
}


StatelessRandomNormalV3Tiling::StatelessRandomNormalV3Tiling(gert::TilingContext* ctx) : RandomTilingArch35(ctx, BuildOpConfig()){}

ge::graphStatus StatelessRandomNormalV3Tiling::UniqueProcess()
{
    uint32_t isRandom = 0;

    auto meanTensor = context_->GetInputTensor(INPUT_IDX_MEAN);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanTensor);
    if (meanTensor->GetShapeSize() == 1) {
        isRandom |= MEAN_SCALAR_FLAG;
    }

    auto stdevTensor = context_->GetInputTensor(INPUT_IDX_STDEV);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stdevTensor);
    if (stdevTensor->GetShapeSize() == 1) {
        isRandom |= STDEV_SCALAR_FLAG;
    }

    tilingData_.isRandom = isRandom;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4StatelessRandomNormalV3Tiling(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessRandomNormalV3Tiling");
}

static ge::graphStatus TilingStatelessRandomNormalV3(gert::TilingContext* tilingContext)
{
    OP_LOGD(tilingContext, "Entering TilingStatelessRandomNormalV3");
    StatelessRandomNormalV3Tiling tilingObj(tilingContext);
    return tilingObj.DoTiling();
}

IMPL_OP_OPTILING(StatelessRandomNormalV3)
    .Tiling(TilingStatelessRandomNormalV3)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessRandomNormalV3Tiling)
    .TilingInputsDataDependency({INPUT_IDX_KEY, INPUT_IDX_COUNTER, INPUT_IDX_ALG});

} // namespace optiling