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

/*!
 * \file square_v2_proto.h
 * \brief
 */
 
#ifndef OPS_OP_PROTO_INC_DIV_H_
#define OPS_OP_PROTO_INC_DIV_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
* @brief Returns the element-wise square of the input tensor.
* @par Inputs:
* One input:
*   @li x: A Tensor of type float32 or float16. Supports arbitrary rank (ND format).

* @par Outputs:
*   @li y: A Tensor of the same shape and type as x, containing element-wise square values.

* @par Third-party framework compatibility
* Compatible with the TensorFlow operator Square.
*/
REG_OP(SquareV2)
.INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16}))
.OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
.OP_END_FACTORY_REG(SquareV2)

} // namespace ge

#endif // OPS_OP_PROTO_INC_SquareV2_H_
