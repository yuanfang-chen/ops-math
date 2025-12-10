/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FLOOR_MOD_PROTO_H
#define FLOOR_MOD_PROTO_H

namespace ge {
/**
 * @brief For each element, returns `x1 - floor(x1 / x2) * x2`. The result has the same sign as the divisor y.

 * @par Inputs:
 * x1: An ND tensor. Support 1D ~ 8D. Must be one of the following types:
 * bfloat16, float16, float32, int32.
 * x2: An ND tensor. Support 1D ~ 8D. Must have the same shape and format as input "x1". Must be one of the following types:
 * bfloat16, float16, float32, int32.

 * @par Outputs:
 * y: An ND tensor. Support 1D ~ 8D. Must have the same shape and format as input "x1", Must be one of the following types:
 * bfloat16, float16, float32, int32.

 * @par Third-party framework compatibility.
 * Compatible with tensorflow FloorMod operator.
 */
REG_OP(FloorMod)
    .INPUT(x1, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .INPUT(x2, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .OP_END_FACTORY_REG(FloorMod)
} // namespace ge

#endif