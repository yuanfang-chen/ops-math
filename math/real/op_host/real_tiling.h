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

constexpr int64_t CORE_MINEST_NUM = 128;
constexpr int64_t RESERVED_UB_SIZE = 1024;
constexpr int64_t DOUBLE_UB_SIZE = 2;
constexpr int32_t UB_CALCU_BIT_THIRTYTWO_RADIO = 3;
constexpr int32_t UB_CALCU_BIT_SIXTEEN_RADIO = 4;
constexpr size_t RESERVED_WORKSPACE = static_cast<size_t>(16 * 1024 * 1024);

BEGIN_TILING_DATA_DEF(RealTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalCoreNum)     // 物理总核数
TILING_DATA_FIELD_DEF(int64_t, totalUbSize)      // 总UB可用大小
TILING_DATA_FIELD_DEF(int64_t, totalLength)      // 总处理元素个数
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum)      // 使用核数
TILING_DATA_FIELD_DEF(int64_t, ubOneLoopNum)     // 单次循环UB可以处理元素个数上限
TILING_DATA_FIELD_DEF(int64_t, numOfPerCore)     // 非尾核处理元素个数
TILING_DATA_FIELD_DEF(int64_t, loopOfPerCore)    // 非尾核中loop次数
TILING_DATA_FIELD_DEF(int64_t, perOfPerCore)     // 非尾核中非尾loop每次处理元素个数
TILING_DATA_FIELD_DEF(int64_t, tailOfPerCore)    // 非尾核中尾loop处理元素个数
TILING_DATA_FIELD_DEF(int64_t, numOfTailCore)    // 尾核处理元素个数
TILING_DATA_FIELD_DEF(int64_t, loopOfTailCore)   // 尾核中loop次数
TILING_DATA_FIELD_DEF(int64_t, perOfTailCore)    // 尾核中非尾loop处理元素个数
TILING_DATA_FIELD_DEF(int64_t, tailOfTailCore)   // 尾核中尾loop处理的元素个数
TILING_DATA_FIELD_DEF(int64_t, tilingKey)        // tilingKey
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(Real, RealTilingData)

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
};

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
