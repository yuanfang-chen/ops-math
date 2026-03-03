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
 * \file deepnorm_proto.h
 * \brief DeepNorm算子原型定义
（图模式）
 */
#ifndef GE_OP_DEEPNORM_PROTO_H
#define GE_OP_DEEPNORM_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief DeepNorm operator for deep normalization with residual connection.

* @par Inputs:
* x: Input tensor with shape [N, C, H, W] or any ND format, must be one of the following types: float, float16, bfloat16.
* gx: Residual tensor with same shape as x, must be one of the following types: float, float16, bfloat16.
* gamma: Scale parameter tensor, shape determines reduction dimensions, must be one of the following types: float, float16, bfloat16.
* beta: Shift parameter tensor with same shape as gamma, must be one of the following types: float, float16, bfloat16.

* @par Attributes:
* @li alpha: An optional float. Fusion coefficient for residual connection, default is 0.3, range is [0, 1].
* @li epsilon: An optional float. Numerical stability parameter, default is 1e-6, must be > 0.

* @par Outputs:
* mean: Mean tensor with same rank as x, reduction dimensions set to 1, data type is float.
* rstd: Reciprocal standard deviation tensor with same shape as mean, data type is float.
* y: Normalized output tensor with same shape and data type as x.

* @attention Constraints:
* x and gx must have the same shape.
* gamma and beta must have the same shape.
* gamma/beta must have the same rank as x.
* All input tensors must have the same data type.
* mean and rstd output data type is always float.
* y output data type is the same as input data type.
*/
REG_OP(Deepnorm)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(beta, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(mean, TensorType({DT_FLOAT}))
    .OUTPUT(rstd, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(alpha, Float, 0.3f)
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END_FACTORY_REG(Deepnorm);
}
#endif // GE_OP_DEEPNORM_PROTO_H
