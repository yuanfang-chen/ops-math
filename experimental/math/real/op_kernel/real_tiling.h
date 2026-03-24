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

struct RealTilingData {
    int64_t totalCoreNum = 0;
    int64_t totalUbSize = 0;
    int64_t totalLength = 0;
    int64_t usedCoreNum = 0;
    int64_t ubOneLoopNum = 0;
    int64_t numOfPerCore = 0;
    int64_t loopOfPerCore = 0;
    int64_t perOfPerCore = 0;
    int64_t tailOfPerCore = 0;
    int64_t numOfTailCore = 0;
    int64_t loopOfTailCore = 0;
    int64_t perOfTailCore = 0;
    int64_t tailOfTailCore = 0;
    int64_t tilingKey = 0;
};

struct RealTilingParam {
    int64_t totalCoreNum;
    int64_t totalUbSize;
    int64_t totalLength;
    int64_t usedCoreNum;
    int64_t ubOneLoopNum;
    int64_t numOfPerCore;
    int64_t loopOfPerCore;
    int64_t perOfPerCore;
    int64_t tailOfPerCore;
    int64_t numOfTailCore;
    int64_t loopOfTailCore;
    int64_t perOfTailCore;
    int64_t tailOfTailCore;
    int64_t tilingKey;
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
