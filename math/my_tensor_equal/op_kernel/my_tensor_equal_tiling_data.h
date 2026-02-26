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
 * \file my_tensor_equal_tiling_data.h
 * \brief MyTensorEqual tiling data with registration (for Host/Tiling code)
 */

#ifndef MY_TENSOR_EQUAL_TILING_DATA_H_
#define MY_TENSOR_EQUAL_TILING_DATA_H_

#include "register/tilingdata_base.h"
#include "my_tensor_equal_tiling_struct.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MyTensorEqualTilingData)
    TILING_DATA_FIELD_DEF(int64_t, inputShapeSize);
    TILING_DATA_FIELD_DEF(int64_t, inputDtypeSize);
    TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
    TILING_DATA_FIELD_DEF(int64_t, ubSize);
    TILING_DATA_FIELD_DEF(int64_t, ubFactor);
    TILING_DATA_FIELD_DEF(int64_t, perCoreLoopTimes);
    TILING_DATA_FIELD_DEF(int64_t, tailCoreLoopTimes);
    TILING_DATA_FIELD_DEF(int64_t, perCoreTailFactor);
    TILING_DATA_FIELD_DEF(int64_t, tailCoreTailFactor);
    TILING_DATA_FIELD_DEF(int64_t, tilingKey);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(MyTensorEqual, MyTensorEqualTilingData)
}

#endif
