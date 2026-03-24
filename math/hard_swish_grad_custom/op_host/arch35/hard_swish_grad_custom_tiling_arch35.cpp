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
 * ile hard_swish_grad_custom_tiling_arch35.cpp
 * rief tiling for hard swish grad custom
 */

#include "register/op_impl_registry.h"
#include "op_host/tiling_util.h"

namespace optiling {
static ge::graphStatus Tiling4HardSwishGradCustom(gert::TilingContext* context) {
    auto compileInfo = context->GetCompileInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    int32_t blockSize = 256;
    int32_t totalSize = 1;
    for (int32_t i = 0; i < context->GetInputShape(0)->GetDimNum(); i++) {
        totalSize *= context->GetInputShape(0)->GetDim(i);
    }

    int32_t gridSize = (totalSize + blockSize - 1) / blockSize;
    context->SetBlockDim(gridSize);
    context->SetTileDim(0, blockSize);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4HardSwishGradCustom(gert::TilingParseContext* context) {
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HardSwishGradCustom).Tiling(Tiling4HardSwishGradCustom).TilingParse(TilingPrepare4HardSwishGradCustom);
} // namespace