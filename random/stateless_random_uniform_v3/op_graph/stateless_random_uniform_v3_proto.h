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
 * \file stateless_random_uniform_v3_proto.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_STATELESS_RANDOM_UNIFORM_V3_H_
#define OPS_BUILT_IN_OP_PROTO_INC_STATELESS_RANDOM_UNIFORM_V3_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
* @brief Outputs pseudorandom values from a uniform distribution in [from, to). \n

* @par Inputs:
* @li shape: 1-D or empty tensor. The shape of the output tensor. Must be one of the following types: int32, int64.
* @li key: shape[1]. Key for the counter-based RNG algorithm. Must be one of the following types: uint64.
* @li counter: 1-D. Initial counter for the counter-based RNG algorithm. Must be one of the following types: uint64.
* @li alg: 0-D. The RNG(random number generator) algorithm. Must be one of the following types: int32.
* @li from: 0-D scalar. Lower bound of the random range (inclusive). Must be one of the following types: float.
* @li to: 0-D scalar. Upper bound of the random range (exclusive). Must be one of the following types: float. \n

* @par Attributes:
* @li dtype: Output data type. Must be one of the following types: float16, bfloat16, float32. Defaults to float32.
* @li israndom: Range scaling mode. 0 = Uniform mode (from/to are float, formula: x*(to-from)+from),
*               1 = Random mode (from/to are integer-valued floats, formula: x*to-(x*from-from)).
*               Defaults to 0. \n

* @par Outputs:
* y: Returns random values with specified shape. Values are in [from, to).
* Must be one of the following types: float16, bfloat16, float32. \n

* @par Third-party framework compatibility
* Compatible with TensorFlow StatelessRandomUniformV2 operator.
*/

REG_OP(StatelessRandomUniformV3)
    .INPUT(shape,   TensorType({DT_INT32, DT_INT64}))
    .INPUT(key,     TensorType({DT_UINT64}))
    .INPUT(counter, TensorType({DT_UINT64}))
    .INPUT(alg,     TensorType({DT_INT32}))
    .INPUT(from,    TensorType({DT_FLOAT}))
    .INPUT(to,      TensorType({DT_FLOAT}))
    .OUTPUT(y,      TensorType({DT_FLOAT, DT_BF16, DT_FLOAT16}))
    .ATTR(dtype,    Type, DT_FLOAT)
    .ATTR(israndom, Int,  0)
    .OP_END_FACTORY_REG(StatelessRandomUniformV3)

} // namespace ge

#endif // OPS_BUILT_IN_OP_PROTO_INC_STATELESS_RANDOM_UNIFORM_V3_H_