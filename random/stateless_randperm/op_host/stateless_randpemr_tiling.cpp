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
 * \file stateless_randperm_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "register/op_def_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "arch35/stateless_randperm_tiling_arch35.h"

namespace optiling {
static ge::graphStatus TilingStatelessRandperm(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("TilingStatelessRandperm", "Tiling context is nullptr!"),
                return ge::GRAPH_FAILED);

    OP_LOGD(context, "TilingStatelessRandperm enter");

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    StatelessRandpermTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForStatelessRandperm(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr,
                OP_LOGE("TilingPrepareForStatelessRandperm", "Tiling context is nullptr!"),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "TilingPrepareForStatelessRandperm start");
    
    auto compileInfo = context->GetCompiledInfo<StatelessRandpermCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm;
    ascPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);
    
    OP_LOGD(context->GetNodeName(), "TilingPrepareForStatelessRandperm end");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(StatelessRandperm)
    .Tiling(TilingStatelessRandperm)
    .TilingParse<StatelessRandpermCompileInfo>(TilingPrepareForStatelessRandperm)
    .TilingInputsDataDependency({INPUT_IDX_N, INPUT_IDX_SEED, INPUT_IDX_OFFSET});

}   // namespace optiling