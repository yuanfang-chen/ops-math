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
 * \file sigmoid_cross_entropy_with_logits_v2_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling_base/tiling_templates_registry.h"
#include "sigmoid_cross_entropy_with_logits_v2/op_kernel/sigmoid_cross_entropy_with_logits_v2_tiling_data.h"
#include "sigmoid_cross_entropy_with_logits_v2/op_kernel/sigmoid_cross_entropy_with_logits_v2_tiling_key.h"

namespace optiling {

struct SigmoidCrossEntropyWithLogitsV2CompileInfo {};

// tiling 分发入口
static ge::graphStatus SigmoidCrossEntropyWithLogitsV2TilingFunc(gert::TilingContext* context)
{
}

static ge::graphStatus TilingParseForSigmoidCrossEntropyWithLogitsV2([[maybe_unused]] gert::TilingParseContext* context)
{   
}

// tiling注册入口.
IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsV2).Tiling(SigmoidCrossEntropyWithLogitsV2TilingFunc).TilingParse<SigmoidCrossEntropyWithLogitsV2CompileInfo>(TilingParseForSigmoidCrossEntropyWithLogitsV2);
} // namespace optiling
