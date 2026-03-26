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
 * \file split_v_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/split_v_tiling_data.h"
#include "../op_kernel/split_v_tiling_key.h"
#include "arch32/split_v_tiling_strategy.h"

namespace optiling {

struct SplitVCompileInfo {};

// tiling 分发入口
static ge::graphStatus SplitVTilingFunc(gert::TilingContext* context)
{
    return DispatchSplitVStrategies(context);
}

static ge::graphStatus TilingParseForSplitV([[maybe_unused]] gert::TilingParseContext* context)
{   
    // AscendC 算子可以直接返回SUCCESS提升性能，硬件信息可在运行时获取
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(SplitV)
    .Tiling(SplitVTilingFunc, sizeof(SplitVTilingData) + 10)
    .TilingParse<SplitVCompileInfo>(TilingParseForSplitV)
    .TilingInputsDataDependency({1, 2});
} // namespace optiling
