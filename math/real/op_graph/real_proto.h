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
 * \file real_proto.h
 * \brief
 */
#ifndef OPS_OP_REAL_PROTO_H_
#define OPS_OP_REAL_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge
{
/**
* @brief For complex tensors, return the real part as a real tensor. For real tensors, return the tensor itself.

* @par Inputs:
* One inputs, including:
* @li x: A ND Tensor.
* Must be one of the following types: float16, float32, complex32, complex64. \n

* @par Outputs:
* y: A ND Tensor. If the dtype of x is complex32, the dtype of y is float16. If the dtype of x is complex64,
     the dtype of y is float32. If x is a real number, the dtype of y is the same as that of x. \n

* @par Third-party framework compatibility
* Compatible with the Pytorch operator Real.
*/
REG_OP(Real)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_COMPLEX32, DT_COMPLEX64, DT_COMPLEX128}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_DOUBLE}))
    .OP_END_FACTORY_REG(Real)
} // namespace ge
#endif