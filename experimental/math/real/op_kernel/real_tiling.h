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
 * \brief real tiling h
 */

#ifndef CANN_CUSTOM_OPS_REAL_TILING_H
#define CANN_CUSTOM_OPS_REAL_TILING_H

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

constexpr int64_t CORE_MINEST_NUM = 128;
constexpr int64_t RESERVED_UB_SIZE = 256;
constexpr size_t RESERVED_WORKSPACE = static_cast<size_t>(16 * 1024 * 1024);

// Performance optimization: Reduced TilingData structure size
// Best Practice: 限制TilingData结构大小
// Removed totalCoreNum and totalUbSize as they can be obtained from platform info
// Combined tail core parameters with per-core parameters using a flag
struct RealTilingData {
    int64_t totalLength = 0;         // Total data length
    int64_t usedCoreNum = 0;         // Number of cores used
    int64_t ubOneLoopNum = 0;        // Elements per UB loop
    int64_t perOfCore = 0;           // Elements per core per loop
    int64_t loopOfCore = 0;          // Loops per core
    int64_t tailOfCore = 0;          // Tail elements for last loop
    int64_t tailCoreLength = 0;      // Total elements for tail core (0 if all cores equal)
    int64_t tilingKey = 0;           // Tiling key for mode selection
};

// Performance optimization: Reduced TilingParam structure size
// Best Practice: 限制TilingData结构大小
struct RealTilingParam {
    int64_t totalCoreNum;      // Available AIV cores (from platform)
    int64_t totalUbSize;       // Available UB size (from platform)
    int64_t totalLength;       // Total data length
    int64_t usedCoreNum;       // Number of cores used
    int64_t ubOneLoopNum;      // Elements per UB loop
    int64_t perOfCore;         // Elements per core per loop
    int64_t loopOfCore;        // Loops per core
    int64_t tailOfCore;        // Tail elements for last loop
    int64_t tailCoreLength;    // Total elements for tail core (0 if all cores equal)
    int64_t tilingKey;         // Tiling key for mode selection
};

struct RealCompileInfo {
    int32_t totalCoreNum = 30;
    uint64_t ubSizePlatForm = 0;
};

enum class RealTilingKey : int64_t {
    TILINGKEY_COMPLEX32 = 1,
    TILINGKEY_COMPLEX64 = 2,
    TILINGKEY_COMPLEX128 = 3,
    TILINGKEY_FLOAT16 = 4,
    TILINGKEY_FLOAT = 5,
};

namespace optiling {

constexpr int64_t CORE_MINEST_NUM = 128;
constexpr int64_t RESERVED_UB_SIZE = 256;
constexpr size_t RESERVED_WORKSPACE = static_cast<size_t>(16 * 1024 * 1024);

} // namespace optiling
#endif // CANN_CUSTOM_OPS_REAL_TILING_H
