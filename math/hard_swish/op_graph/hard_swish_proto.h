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
 * \file hard_swish_proto.h
 * \brief HardSwish operator prototype
 */
#ifndef HARD_SWISH_PROTO_H_
#define HARD_SWISH_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief HardSwish activation function: y = x * min(max(x + 3, 0), 6) / 6
*@par Inputs:
* x: A ND Tensor. Must be one of the following types: float16, float32.

*@par Outputs:
* y: A ND Tensor. Same type as input x.
*@par Third-party framework compatibility
*Compatible with the PyTorch operator Hardswish.
*/
REG_OP(HardSwish)
    .INPUT(
        x, TensorType(
                { DT_FLOAT16, DT_FLOAT }))
    .OUTPUT(
        y, TensorType(
               { DT_FLOAT16, DT_FLOAT }))
    .OP_END_FACTORY_REG(HardSwish)
} // namespace ge
#endif // HARD_SWISH_PROTO_H_
