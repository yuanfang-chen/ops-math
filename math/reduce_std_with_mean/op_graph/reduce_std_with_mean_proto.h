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
 * \file reduce_std_with_mean_proto.h
 * \brief
 */
#ifndef REDUCE_STD_WITH_MEAN_PROTO_H_
#define REDUCE_STD_WITH_MEAN_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Computes standard deviation or reciprocal standard deviation across dimensions
 * using the precomputed mean tensor that has already been expanded to the same shape as x.
 *
 * @par Inputs:
 * Two inputs, including:
 * @li x: A Tensor. Must be one of the following types: float32, float16, bfloat16.
 * @li mean: A Tensor. Must have the same shape, type and format as x.
 *
 * @par Attributes:
 * @li dim: An optional list of dimensions to reduce. Defaults to {}.
 * @li unbiased: An optional bool. If true, uses the corrected denominator. Defaults to true.
 * @li keepdim: An optional bool. If true, retains reduced dimensions with length 1. Defaults to false.
 * @li invert: An optional bool. If true, outputs rsqrt(variance + epsilon). Defaults to false.
 * @li epsilon: An optional float used by the reciprocal standard deviation path. Defaults to 0.001.
 * @li correction: An optional int used when unbiased is true. Defaults to 1.
 *
 * @par Outputs:
 * y: A Tensor. Has the same type and format as x.
 *
 * @par Third-party framework compatibility:
 * Compatible with the custom ReduceStdWithMean operator used by the current PyTorch/GE adaptation path.
 */
REG_OP(ReduceStdWithMeanCustom)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(mean, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(dim, ListInt, {})
    .ATTR(unbiased, Bool, true)
    .ATTR(keepdim, Bool, false)
    .ATTR(invert, Bool, false)
    .ATTR(epsilon, Float, 0.001)
    .ATTR(correction, Int, 1)
    .OP_END_FACTORY_REG(ReduceStdWithMeanCustom)

}  // namespace ge

#endif  // REDUCE_STD_WITH_MEAN_PROTO_H_
