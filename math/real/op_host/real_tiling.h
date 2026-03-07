/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_tiling.h
 * \brief Real operator tiling data structure for Ascend910B
 */
#ifndef OPS_BUILD_IN_OP_TILING_RUNTIME_REAL_H
#define OPS_BUILD_IN_OP_TILING_RUNTIME_REAL_H

#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/real_tiling_def.h"

namespace optiling {

// Register tiling data class for serialization
BEGIN_TILING_DATA_DEF(RealTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalLength);
TILING_DATA_FIELD_DEF(int64_t, tileLength);
TILING_DATA_FIELD_DEF(int64_t, formerNum);
TILING_DATA_FIELD_DEF(int64_t, tailNum);
TILING_DATA_FIELD_DEF(int64_t, formerLength);
TILING_DATA_FIELD_DEF(int64_t, tailLength);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Real, RealTilingData)

struct RealCompileInfo {
    int32_t totalCoreNum = 30;
    uint64_t ubSizePlatForm = 0;
};

} // namespace optiling
#endif // OPS_BUILD_IN_OP_TILING_RUNTIME_REAL_H
