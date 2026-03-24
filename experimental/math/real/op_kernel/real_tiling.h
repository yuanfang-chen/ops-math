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

namespace optiling {

constexpr int64_t CORE_MINEST_NUM = 128;
constexpr int64_t RESERVED_UB_SIZE = 256;
constexpr size_t RESERVED_WORKSPACE = static_cast<size_t>(16 * 1024 * 1024);

struct RealTilingData {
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

    // Getter methods
    int64_t get_totalCoreNum() const { return totalCoreNum; }
    int64_t get_totalUbSize() const { return totalUbSize; }
    int64_t get_totalLength() const { return totalLength; }
    int64_t get_usedCoreNum() const { return usedCoreNum; }
    int64_t get_ubOneLoopNum() const { return ubOneLoopNum; }
    int64_t get_numOfPerCore() const { return numOfPerCore; }
    int64_t get_loopOfPerCore() const { return loopOfPerCore; }
    int64_t get_perOfPerCore() const { return perOfPerCore; }
    int64_t get_tailOfPerCore() const { return tailOfPerCore; }
    int64_t get_numOfTailCore() const { return numOfTailCore; }
    int64_t get_loopOfTailCore() const { return loopOfTailCore; }
    int64_t get_perOfTailCore() const { return perOfTailCore; }
    int64_t get_tailOfTailCore() const { return tailOfTailCore; }
    int64_t get_tilingKey() const { return tilingKey; }

    // Setter methods
    void set_totalCoreNum(int64_t value) { totalCoreNum = value; }
    void set_totalUbSize(int64_t value) { totalUbSize = value; }
    void set_totalLength(int64_t value) { totalLength = value; }
    void set_usedCoreNum(int64_t value) { usedCoreNum = value; }
    void set_ubOneLoopNum(int64_t value) { ubOneLoopNum = value; }
    void set_numOfPerCore(int64_t value) { numOfPerCore = value; }
    void set_loopOfPerCore(int64_t value) { loopOfPerCore = value; }
    void set_perOfPerCore(int64_t value) { perOfPerCore = value; }
    void set_tailOfPerCore(int64_t value) { tailOfPerCore = value; }
    void set_numOfTailCore(int64_t value) { numOfTailCore = value; }
    void set_loopOfTailCore(int64_t value) { loopOfTailCore = value; }
    void set_perOfTailCore(int64_t value) { perOfTailCore = value; }
    void set_tailOfTailCore(int64_t value) { tailOfTailCore = value; }
    void set_tilingKey(int64_t value) { tilingKey = value; }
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
    TILINGKEY_FLOAT16 = 4,
    TILINGKEY_FLOAT = 5
};

} // namespace optiling
#endif // CANN_CUSTOM_OPS_REAL_TILING_H
