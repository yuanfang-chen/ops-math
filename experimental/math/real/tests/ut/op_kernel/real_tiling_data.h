/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file real_tiling_data.h
 * \brief Real tiling data structure for UT
 */

#ifndef CANN_CUSTOM_OPS_REAL_TILING_DATA_UT_H
#define CANN_CUSTOM_OPS_REAL_TILING_DATA_UT_H

#include <cstdint>

namespace optiling {

struct RealTilingData {
    int64_t totalCoreNum = 0;      // 物理总核数
    int64_t totalUbSize = 0;       // 总UB可用大小
    int64_t totalLength = 0;       // 总处理元素个数
    int64_t usedCoreNum = 0;       // 使用核数
    int64_t ubOneLoopNum = 0;      // 单次循环UB可以处理元素个数上限
    int64_t numOfPerCore = 0;      // 非尾核处理元素个数
    int64_t loopOfPerCore = 0;     // 非尾核中loop次数
    int64_t perOfPerCore = 0;      // 非尾核中非尾loop每次处理元素个数
    int64_t tailOfPerCore = 0;     // 非尾核中尾loop处理元素个数
    int64_t numOfTailCore = 0;     // 尾核处理元素个数
    int64_t loopOfTailCore = 0;    // 尾核中loop次数
    int64_t perOfTailCore = 0;     // 尾核中非尾loop处理元素个数
    int64_t tailOfTailCore = 0;    // 尾核中尾loop处理的元素个数
    int64_t tilingKey = 0;         // tilingKey
};

} // namespace optiling

#endif // CANN_CUSTOM_OPS_REAL_TILING_DATA_UT_H
