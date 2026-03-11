/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_tiling.h
 * \brief Real operator tiling data structure for Ascend910B
 */
#ifndef CANN_CUSTOM_OPS_REAL_TILING_H
#define CANN_CUSTOM_OPS_REAL_TILING_H

#include "register/tilingdata_base.h"
#include "op_host/tiling_base.h"
#include "platform/platform_ascendc.h"

namespace optiling {
constexpr int32_t WORK_SPACE_SIZE = 32;

BEGIN_TILING_DATA_DEF(RealTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalLength)
TILING_DATA_FIELD_DEF(int64_t, tileLength)
TILING_DATA_FIELD_DEF(int64_t, realCoreNum)
TILING_DATA_FIELD_DEF(int64_t, numPerCore)
TILING_DATA_FIELD_DEF(int64_t, formerNum)
TILING_DATA_FIELD_DEF(int64_t, tailNum)
TILING_DATA_FIELD_DEF(int64_t, formerLength)
TILING_DATA_FIELD_DEF(int64_t, tailLength)
TILING_DATA_FIELD_DEF(int64_t, tilingKey)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Real_1, RealTilingData)
REGISTER_TILING_DATA_CLASS(Real_2, RealTilingData)
REGISTER_TILING_DATA_CLASS(Real_4, RealTilingData)
REGISTER_TILING_DATA_CLASS(Real_5, RealTilingData)

struct RealCompileInfo {
    int32_t totalCoreNum = 30;
    uint64_t ubSizePlatForm = 0;
    NpuArch npuArch = NpuArch::DAV_2201;
};

enum class RealTilingKey : int64_t {
    TILINGKEY_COMPLEX32 = 1,
    TILINGKEY_COMPLEX64 = 2,
    TILINGKEY_FLOAT16 = 4,
    TILINGKEY_FLOAT = 5
};

// Tiling key constants for kernel
constexpr uint64_t COMPLEX32_MODE = 1UL;
constexpr uint64_t COMPLEX64_MODE = 2UL;
constexpr uint64_t FLOAT16_MODE = 4UL;
constexpr uint64_t FLOAT_MODE = 5UL;

} // namespace optiling
#endif // CANN_CUSTOM_OPS_REAL_TILING_H
