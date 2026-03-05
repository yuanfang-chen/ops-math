/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NORM_RMSNORM_OP_HOST_ARCH32_MY_RMS_NORM_TILING_ARCH32_H
#define NORM_RMSNORM_OP_HOST_ARCH32_MY_RMS_NORM_TILING_ARCH32_H

#include "register/op_impl_registry.h"

namespace optiling {

struct MyRmsNormCompileInfo {
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
};

ge::graphStatus Tiling4MyRmsNorm(gert::TilingContext* context);
ge::graphStatus TilingParse4MyRmsNorm(gert::TilingParseContext* context);

} // namespace optiling

#endif // NORM_RMSNORM_OP_HOST_ARCH32_MY_RMS_NORM_TILING_ARCH32_H
