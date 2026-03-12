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
 * \file my_apply_adam_w_v2_tiling.h
 * \brief Tiling data structure and utilities for my_apply_adam_w_v2 operator
 */

#ifndef MY_APPLY_ADAM_W_V2_TILING_H
#define MY_APPLY_ADAM_W_V2_TILING_H

#include <cstdint>
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(MyApplyAdamWV2TilingData)
    TILING_DATA_FIELD_DEF(int64_t, totalNum);
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, blockFactor);
    TILING_DATA_FIELD_DEF(int64_t, ubFactor);
    TILING_DATA_FIELD_DEF(float, lr);
    TILING_DATA_FIELD_DEF(float, beta1);
    TILING_DATA_FIELD_DEF(float, beta2);
    TILING_DATA_FIELD_DEF(float, epsilon);
    TILING_DATA_FIELD_DEF(float, weightDecay);
    TILING_DATA_FIELD_DEF(int64_t, amsgrad);
    TILING_DATA_FIELD_DEF(int64_t, maximize);
    TILING_DATA_FIELD_DEF(int64_t, step);
    TILING_DATA_FIELD_DEF(int64_t, tilingKey);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(MyApplyAdamWV2, MyApplyAdamWV2TilingData)

struct MyApplyAdamWV2CompileInfo {
    uint64_t coreNum = 0;
    uint64_t ubSize = 0;
};

const int64_t TILING_KEY_FP32 = 0;
const int64_t TILING_KEY_FP16 = 1;
const int64_t TILING_KEY_BF16 = 2;

}  // namespace optiling

#endif  // MY_APPLY_ADAM_W_V2_TILING_H
