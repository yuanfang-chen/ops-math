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
 * \file real_tiling_data.h
 * \brief Real operator tiling data structure for kernel side
 */

#ifndef CANN_CUSTOM_OPS_REAL_TILING_DATA_H
#define CANN_CUSTOM_OPS_REAL_TILING_DATA_H

#include "kernel_tiling/kernel_tiling.h"

namespace AscendC {

struct RealTilingData {
    int64_t totalCoreNum;     // 物理总核数
    int64_t totalUbSize;      // 总UB可用大小
    int64_t totalLength;      // 总处理元素个数
    int64_t usedCoreNum;      // 使用核数
    int64_t ubOneLoopNum;     // 单次循环UB可以处理元素个数上限
    int64_t numOfPerCore;     // 非尾核处理元素个数
    int64_t loopOfPerCore;    // 非尾核中loop次数
    int64_t perOfPerCore;     // 非尾核中非尾loop每次处理元素个数
    int64_t tailOfPerCore;    // 非尾核中尾loop处理元素个数
    int64_t numOfTailCore;    // 尾核处理元素个数
    int64_t loopOfTailCore;   // 尾核中loop次数
    int64_t perOfTailCore;    // 尾核中非尾loop处理元素个数
    int64_t tailOfTailCore;   // 尾核中尾loop处理的元素个数
    int64_t tilingKey;        // tilingKey

    __aicore__ inline int64_t get_totalCoreNum() const { return totalCoreNum; }
    __aicore__ inline int64_t get_totalUbSize() const { return totalUbSize; }
    __aicore__ inline int64_t get_totalLength() const { return totalLength; }
    __aicore__ inline int64_t get_usedCoreNum() const { return usedCoreNum; }
    __aicore__ inline int64_t get_ubOneLoopNum() const { return ubOneLoopNum; }
    __aicore__ inline int64_t get_numOfPerCore() const { return numOfPerCore; }
    __aicore__ inline int64_t get_loopOfPerCore() const { return loopOfPerCore; }
    __aicore__ inline int64_t get_perOfPerCore() const { return perOfPerCore; }
    __aicore__ inline int64_t get_tailOfPerCore() const { return tailOfPerCore; }
    __aicore__ inline int64_t get_numOfTailCore() const { return numOfTailCore; }
    __aicore__ inline int64_t get_loopOfTailCore() const { return loopOfTailCore; }
    __aicore__ inline int64_t get_perOfTailCore() const { return perOfTailCore; }
    __aicore__ inline int64_t get_tailOfTailCore() const { return tailOfTailCore; }
    __aicore__ inline int64_t get_tilingKey() const { return tilingKey; }

    __aicore__ inline void set_totalCoreNum(int64_t val) { totalCoreNum = val; }
    __aicore__ inline void set_totalUbSize(int64_t val) { totalUbSize = val; }
    __aicore__ inline void set_totalLength(int64_t val) { totalLength = val; }
    __aicore__ inline void set_usedCoreNum(int64_t val) { usedCoreNum = val; }
    __aicore__ inline void set_ubOneLoopNum(int64_t val) { ubOneLoopNum = val; }
    __aicore__ inline void set_numOfPerCore(int64_t val) { numOfPerCore = val; }
    __aicore__ inline void set_loopOfPerCore(int64_t val) { loopOfPerCore = val; }
    __aicore__ inline void set_perOfPerCore(int64_t val) { perOfPerCore = val; }
    __aicore__ inline void set_tailOfPerCore(int64_t val) { tailOfPerCore = val; }
    __aicore__ inline void set_numOfTailCore(int64_t val) { numOfTailCore = val; }
    __aicore__ inline void set_loopOfTailCore(int64_t val) { loopOfTailCore = val; }
    __aicore__ inline void set_perOfTailCore(int64_t val) { perOfTailCore = val; }
    __aicore__ inline void set_tailOfTailCore(int64_t val) { tailOfTailCore = val; }
    __aicore__ inline void set_tilingKey(int64_t val) { tilingKey = val; }
};

} // namespace AscendC

#endif // CANN_CUSTOM_OPS_REAL_TILING_DATA_H
