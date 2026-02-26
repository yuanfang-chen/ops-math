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
 * \file my_tensor_equal_tiling_struct.h
 * \brief MyTensorEqual tiling data structure (without register macros)
 */

#ifndef MY_TENSOR_EQUAL_TILING_STRUCT_H_
#define MY_TENSOR_EQUAL_TILING_STRUCT_H_

namespace optiling {

struct MyTensorEqualTilingData {
    int64_t inputShapeSize;
    int64_t inputDtypeSize;
    int64_t usedCoreNum;
    int64_t ubSize;
    int64_t ubFactor;
    int64_t perCoreLoopTimes;
    int64_t tailCoreLoopTimes;
    int64_t perCoreTailFactor;
    int64_t tailCoreTailFactor;
    int64_t tilingKey;
};

}

#endif
