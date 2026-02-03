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
 * \file drop_out_v3_tiling_arch35.cpp
 * \brief
 */

#include <vector>
#include <cmath>
#include <algorithm>
#include "drop_out_v3_tiling_arch35.h"

using namespace std;
using namespace ge;
namespace optiling {
constexpr int32_t INDEX_INPUT_X = 0;
constexpr int32_t INDEX_INPUT_P = 2;
constexpr int32_t INDEX_INPUT_SEED = 3;
constexpr int32_t INDEX_INPUT_OFFSET = 4;
constexpr int32_t INDEX_OUTPUT_Y = 0;

OpTilingConfig DropOutV3Tiling::BuildOpConfig()
{
    OpTilingConfig config;

    config.inputCheckRules = {
        {INDEX_INPUT_X, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {0, 1, 2, 3, 4, 5, 6, 7, 8}, nullptr}},
        {INDEX_INPUT_P, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {}, nullptr}},
        {INDEX_INPUT_SEED, {{ge::DT_INT64, ge::DT_INT32}, 1, {}, nullptr}},
        {INDEX_INPUT_OFFSET, {{ge::DT_INT64}, 2, {}, nullptr}}};
    config.outputCheckRules = {
        {INDEX_OUTPUT_Y, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {0, 1, 2, 3, 4, 5, 6, 7, 8}, nullptr}}};
    config.getOutputSize = [](gert::TilingContext* ctx, int64_t& shapeSize) -> ge::graphStatus {
        auto xInputShapePtr = ctx->GetRequiredInputShape(INDEX_INPUT_X);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, xInputShapePtr);
        const auto& shape = Ops::Math::OpTiling::EnsureNotScalar(xInputShapePtr->GetStorageShape());
        shapeSize = 1;
        for (size_t i = 0; i < shape.GetDimNum(); ++i) {
            shapeSize *= shape[i];
        }
        OP_LOGD(ctx->GetNodeName(), "Output shapeSize num is %ld.", shapeSize);
        return ge::GRAPH_SUCCESS;
    };

    config.getKeyAndCounter = [](gert::TilingContext* ctx, uint32_t key[2], uint32_t counter[4]) -> ge::graphStatus {
        static constexpr uint32_t RIGHT_SHIFT_NUM = 32;
        auto constSeedTensor = ctx->GetRequiredInputTensor(INDEX_INPUT_SEED);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, constSeedTensor);
        auto seedDescPtr = ctx->GetRequiredInputDesc(INDEX_INPUT_SEED);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, seedDescPtr);
        uint64_t seedVal = 0;
        auto seedDtype = seedDescPtr->GetDataType();
        if (seedDtype == ge::DT_INT32) {
            const int32_t* constSeedValue = constSeedTensor->GetData<int32_t>();
            OP_CHECK_NULL_WITH_CONTEXT(ctx, constSeedValue);
            seedVal = static_cast<uint64_t>(static_cast<uint32_t>(*constSeedValue));
        } else {
            const int64_t* constSeedValue = constSeedTensor->GetData<int64_t>();
            OP_CHECK_NULL_WITH_CONTEXT(ctx, constSeedValue);
            seedVal = static_cast<uint64_t>(*constSeedValue);
        }
        auto constOffsetTensor = ctx->GetRequiredInputTensor(INDEX_INPUT_OFFSET);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, constOffsetTensor);
        const int64_t* constOffsetValue = constOffsetTensor->GetData<int64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(ctx, constOffsetValue);
        key[0] = static_cast<uint32_t>(seedVal);
        key[1] = static_cast<uint32_t>(seedVal >> RIGHT_SHIFT_NUM);
        uint64_t offset0 = static_cast<uint64_t>(constOffsetValue[0]);
        uint64_t offset1 = static_cast<uint64_t>(constOffsetValue[1]);
        counter[0] = static_cast<uint32_t>(offset0);
        counter[1] = static_cast<uint32_t>(offset0 >> RIGHT_SHIFT_NUM);
        counter[2] = static_cast<uint32_t>(offset1);
        counter[3] = static_cast<uint32_t>(offset1 >> RIGHT_SHIFT_NUM);
        return ge::GRAPH_SUCCESS;
    };

    config.getBufferNum = [](gert::TilingContext* ctx, int64_t& bufNum) -> ge::graphStatus {
        constexpr int64_t DOUBLE_UB_SIZE = 2;
        constexpr int32_t UB_CALCU_RATIO = 5;
        auto inputDesc = ctx->GetInputDesc(INDEX_INPUT_X);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, inputDesc);
        auto inputDtype = inputDesc->GetDataType();
        auto inputDtypeSize = ge::GetSizeByDataType(inputDtype);
        bufNum = inputDtypeSize * DOUBLE_UB_SIZE * UB_CALCU_RATIO;
        return ge::GRAPH_SUCCESS;
    };

    config.sharedTmpBufSize = []() -> int64_t {
        constexpr int64_t DOUBLE_UB_RATIO = 2;
        constexpr uint32_t RESERVED_UB_SIZE = 2048;
        ge::Shape shape({1, RESERVED_UB_SIZE, RESERVED_UB_SIZE});
        uint32_t typeSize = 2, minSize = 0, maxSize = 0;
        AscendC::GetDropOutMaxMinTmpSize(shape, typeSize, false, maxSize, minSize);
        if (maxSize == 0) {
            OP_LOGD("[DropOutV3]", "Tiling GetDropOutMaxMinTmpSize fail.");
            maxSize = RESERVED_UB_SIZE;
        }
        return static_cast<int64_t>(std::min(maxSize, RESERVED_UB_SIZE) * DOUBLE_UB_RATIO);
    }();

    constexpr int64_t DROPOUTV3_CORE_MINEST_NUM = 256;
    config_.coreAlignSize = DROPOUTV3_CORE_MINEST_NUM;

    config.isNeedSyncAll = false;

    return config;
}

DropOutV3Tiling::DropOutV3Tiling(gert::TilingContext* ctx) : RandomTilingArch35(ctx, BuildOpConfig()) {}

static ge::graphStatus TilingDropOutV3(gert::TilingContext* tilingContext)
{
    OP_LOGD(tilingContext, "Entering DropOutV3");
    DropOutV3Tiling tilingObj(tilingContext);
    return tilingObj.DoTiling();
}

static ge::graphStatus TilingPrepare4DropOutV3Tiling(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "DropOutV3");
}

IMPL_OP_OPTILING(DropOutV3)
    .TilingInputsDataDependency({INDEX_INPUT_P, INDEX_INPUT_SEED, INDEX_INPUT_OFFSET})
    .Tiling(TilingDropOutV3)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4DropOutV3Tiling);
} // namespace optiling
