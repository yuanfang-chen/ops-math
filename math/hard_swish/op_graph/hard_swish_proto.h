/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hard_swish_proto.h
 * \brief hard_swish proto definition
 */
#ifndef OP_PROTO_HARD_SWISH_PROTO_H_
#define OP_PROTO_HARD_SWISH_PROTO_H_

#include "graph/operator_reg.h"

namespace ge
{
/**
 *@brief Computes the hard_swish of a tensor.
 * hard_swish(x) = x * clamp(x + 3, 0, 6) / 6

 * @par Inputs:
 * One input, including:
 * x: An ND tensor. Support 1D~8D. Must be one of the following types:
 * float16, float32

 * @par Outputs:
 * y: A ND Tensor. Has the same dtype as "x".

 * @par Third-party framework compatibility
 * Compatible with the PyTorch operator hardswish.
 */
REG_OP(HardSwish)
    .INPUT(x, "T")
    .OUTPUT(y, "T")
    .DATATYPE(T, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(HardSwish)

} // namespace ge
#endif // OP_PROTO_HARD_SWISH_PROTO_H_
