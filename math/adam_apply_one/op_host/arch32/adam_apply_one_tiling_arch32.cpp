/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_tiling_arch32.cpp
 * \brief adam_apply_one_tiling_arch32 source file
 */

#include "adam_apply_one_tiling_arch32.h"
#include <graph/utils/type_utils.h>
#include "../../op_kernel/arch32/adam_apply_one_tiling_key.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

using namespace Ascendc;
using namespace ge;

namespace optiling {

constexpr static uint64_t ADAM_APPLY_ONE_COMMON_TILING_PRIORITY = 0;
constexpr static int32_t INPUT_NUM = 10;
constexpr static int32_t OUTPUT_NUM = 3;
constexpr static uint32_t SMALL_LENGTH_THRESHOLD = 1024;
constexpr static uint32_t MEDIUM_LENGTH_THRESHOLD = 1024 * 1024;
constexpr static uint32_t LARGE_LENGTH_THRESHOLD = 16 * 1024 * 1024;

static ge::graphStatus TilingPrepareForAdamApplyOne(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<AdamApplyOneCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdamApplyOneTiling::GetShapeAttrsInfo()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    for (int32_t inputIdx = 1; inputIdx < INPUT_NUM; inputIdx++) {
        auto inputDesc = context_->GetInputDesc(inputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);

        auto curDtype = inputDesc->GetDataType();
        if (curDtype != input0DType) {
            OP_CHECK_IF(
                curDtype != input0DType,
                OP_LOGE(context_->GetNodeName(), "Input %d dtype not match with input0 dtype.", inputIdx),
                return ge::GRAPH_FAILED);
        }
    }
    for (int32_t outputIdx = 0; outputIdx < OUTPUT_NUM; outputIdx++) {
        auto outputDesc = context_->GetOutputDesc(outputIdx);
        OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);

        auto curDtype = outputDesc->GetDataType();
        if (curDtype != input0DType) {
            OP_CHECK_IF(
                curDtype != input0DType,
                OP_LOGE(context_->GetNodeName(), "Output %d dtype not match with input0 dtype.", outputIdx),
                return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool AdamApplyOneTiling::IsCapable()
{
    return true;
}

ge::graphStatus AdamApplyOneTiling::DoOpTiling()
{
    auto input0Desc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Desc);
    ge::DataType input0DType = input0Desc->GetDataType();
    
    auto input0Shape = input0Desc->GetOriginShape();
    OP_CHECK_NULL_WITH_CONTEXT(context_, input0Shape);
    
    int64_t totalLength = 1;
    for (size_t i = 0; i < input0Shape->GetDimNum(); i++) {
        totalLength *= input0Shape->GetDim(i);
    }
    
    auto compileInfo = context_->GetCompiledInfo<AdamApplyOneCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
    
    uint32_t coreNum = compileInfo->coreNum;
    uint32_t usedCoreNum = 1;
    uint32_t singleCoreLength = totalLength;
    uint32_t tailLength = totalLength;
    uint32_t dtypeSize = ge::TypeUtils::GetDataTypeSize(input0DType);
    
    if (totalLength <= SMALL_LENGTH_THRESHOLD) {
        tilingKey = TILING_KEY_SMALL;
        usedCoreNum = 1;
        singleCoreLength = totalLength;
        tailLength = totalLength;
    } else if (totalLength <= MEDIUM_LENGTH_THRESHOLD) {
        tilingKey = TILING_KEY_MEDIUM;
        usedCoreNum = (totalLength + 4096 - 1) / 4096;
        if (usedCoreNum > coreNum) {
            usedCoreNum = coreNum;
        }
        singleCoreLength = (totalLength + usedCoreNum - 1) / usedCoreNum;
        tailLength = totalLength - (usedCoreNum - 1) * singleCoreLength;
    } else if (totalLength <= LARGE_LENGTH_THRESHOLD) {
        tilingKey = TILING_KEY_LARGE;
        usedCoreNum = coreNum;
        singleCoreLength = (totalLength + usedCoreNum - 1) / usedCoreNum;
        tailLength = totalLength - (usedCoreNum - 1) * singleCoreLength;
    } else {
        tilingKey = TILING_KEY_ALL_CORE;
        usedCoreNum = coreNum;
        singleCoreLength = (totalLength + usedCoreNum - 1) / usedCoreNum;
        tailLength = totalLength - (usedCoreNum - 1) * singleCoreLength;
    }
    
    AdamApplyOneTilingData tilingData;
    tilingData.totalLength = totalLength;
    tilingData.usedCoreNum = usedCoreNum;
    tilingData.singleCoreLength = singleCoreLength;
    tilingData.tailLength = tailLength;
    tilingData.dtypeSize = dtypeSize;
    tilingData.tilingKey = tilingKey;
    
    auto tilingDataPtr = context_->GetTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingDataPtr);
    
    tilingDataPtr->SetData(reinterpret_cast<uint8_t*>(&tilingData), sizeof(AdamApplyOneTilingData));
    
    OP_LOGD(context_->GetNodeName(), "AdamApplyOne tiling: totalLength=%u, usedCoreNum=%u, singleCoreLength=%u, tailLength=%u, tilingKey=%u",
            totalLength, usedCoreNum, singleCoreLength, tailLength, tilingKey);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdamApplyOneTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

uint64_t AdamApplyOneTiling::GetTilingKey() const
{
    return tilingKey;
}

ge::graphStatus AdamApplyOneTiling::GetWorkspaceSize()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdamApplyOneTiling::PostTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdamApplyOneTiling::GetPlatformInfo()
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForAdamApplyOne(gert::TilingContext* context)
{
    OP_LOGD("AdamApplyOneTiling", "Enter TilingForAdamApplyOne");
    if (context == nullptr) {
        OP_LOGE("AdamApplyOneTiling", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = reinterpret_cast<const AdamApplyOneCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    OP_LOGD(context, "Enter ascendc AdamApplyOneTiling");
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(AdamApplyOne)
    .Tiling(TilingForAdamApplyOne)
    .TilingParse<AdamApplyOneCompileInfo>(TilingPrepareForAdamApplyOne);

REGISTER_OPS_TILING_TEMPLATE(AdamApplyOne, AdamApplyOneTiling, ADAM_APPLY_ONE_COMMON_TILING_PRIORITY);
} // namespace optiling
