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
 * \file hard_swish_tiling_arch35.cpp
 * \brief HardSwish tiling implementation for arch35
 */

#include <iostream>
#include "hard_swish_tiling_arch35.h"
#include <graph/utils/type_utils.h>
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "../../op_kernel/arch35/hard_swish_dag.h"

using namespace ge;
using namespace HardSwishNs;

namespace optiling {
constexpr uint64_t HARD_SWISH_TILING_KEY_BF16 = 101;
constexpr uint64_t HARD_SWISH_TILING_KEY_FP16_FP32 = 102;
constexpr uint64_t HARD_SWISH_TILING_KEY_FP32 = 103;
constexpr uint64_t HARD_SWISH_WORKSPACE_RESERVE_BYTE = 16777216;

ge::graphStatus HardSwishTiling::SetTilingData()
{
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = HARD_SWISH_WORKSPACE_RESERVE_BYTE;
    
    if (this->inputDtype == ge::DT_BF16) {
        tilingContext->SetTilingKey(HARD_SWISH_TILING_KEY_BF16);
    } else if (this->inputDtype == ge::DT_FLOAT16) {
        tilingContext->SetTilingKey(HARD_SWISH_TILING_KEY_FP16_FP32);
    } else if (this->inputDtype == ge::DT_FLOAT) {
        tilingContext->SetTilingKey(HARD_SWISH_TILING_KEY_FP32);
    } else {
        OP_LOGE(tilingContext, "HardSwish op unsupported dtype: %d", this->inputDtype);
        return ge::GRAPH_FAILED;
    }
    
    tilingContext->SetBlockDim(tiling->baseTiling.blockNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HardSwishTiling::CalcOutputDtype()
{
    auto inputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, inputDesc);
    this->inputDtype = inputDesc->GetDataType();

    auto outputDesc = tilingContext->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
    this->outputDtype = outputDesc->GetDataType();

    OP_CHECK_IF(this->inputDtype != this->outputDtype,
                OP_LOGE(tilingContext, "HardSwish op input and output dtype not match, check fail"),
                return ge::GRAPH_FAILED);
    
    OP_CHECK_IF(this->inputDtype != ge::DT_BF16 && 
                this->inputDtype != ge::DT_FLOAT16 && 
                this->inputDtype != ge::DT_FLOAT,
                OP_LOGE(tilingContext, "HardSwish op only support bf16/fp16/fp32, got dtype: %d", this->inputDtype),
                return ge::GRAPH_FAILED);
    
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HardSwishTiling::RunTiling()
{
    ElewiseBaseTiling elewiseBaseTiling(tilingContext);
    OP_CHECK_IF(CalcOutputDtype() == ge::GRAPH_FAILED,
                OP_LOGE(tilingContext, "HardSwish op calc output dtype fail"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(elewiseBaseTiling.Run() == ge::GRAPH_FAILED,
                OP_LOGE(tilingContext, "HardSwish op elewise base tiling fail"),
                return ge::GRAPH_FAILED);
    tiling = &elewiseBaseTiling;
    return SetTilingData();
}
} // namespace optiling
