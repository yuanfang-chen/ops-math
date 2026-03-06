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
 * \file my_apply_adam_w_tiling.h
 * \brief Tiling header for my_apply_adam_w operator
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_MY_APPLY_ADAM_W_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_MY_APPLY_ADAM_W_H_
#include <cstdint>
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {

// Host-side tiling data definition using macro (generates getters/setters)
BEGIN_TILING_DATA_DEF(MyApplyAdamWTilingData)
    TILING_DATA_FIELD_DEF(int64_t, totalLength);              // Total number of elements
    TILING_DATA_FIELD_DEF(int64_t, tileNum);                  // Number of tiles
    TILING_DATA_FIELD_DEF(int64_t, tileLength);               // Length per tile
    TILING_DATA_FIELD_DEF(int64_t, numPerCore);               // Number per core
    TILING_DATA_FIELD_DEF(int64_t, realCoreNum);              // Real core number used
    TILING_DATA_FIELD_DEF(int64_t, mainCoreLoopNum);          // Main core loop number
    TILING_DATA_FIELD_DEF(int64_t, mainCoreTailLength);       // Main core tail length
    TILING_DATA_FIELD_DEF(int64_t, dataLength);               // Data length per iteration
    TILING_DATA_FIELD_DEF(int64_t, blockSize);                // Block size
    TILING_DATA_FIELD_DEF(int64_t, bufSize);                   // Buffer size
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MyApplyAdamW, MyApplyAdamWTilingData)

struct MyApplyAdamWCompileInfo {
    bool isRegbase{false};
    int32_t totalCoreNum = 0;
    int64_t ubSize = 0;
};

}  // namespace optiling
#endif  // AIR_CXX_RUNTIME_V2_OP_IMPL_MY_APPLY_ADAM_W_H_
