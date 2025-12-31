/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file relu_grad_proto.h
 * \brief
*/
#ifndef OP_PROTO_RELU_GRAD_PROTO_H_
#define OP_PROTO_RELU_GRAD_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns tanx1.
*@par Inputs:
*Two inputs, including:
* @li x: A NCHW or NHWC Tensor. Must be one of the following types: float32,float16.
* @li y: A NCHW or NHWC Tensor. Must be one of the following types: float32,float16. \n

*@par Outputs:
*y: A NCHW or NHWC Tensor. Must be one of the following types: float32.
*@par Third-party framework compatibility
*Compatible with the TensorFlow operator TanV2.
*/
REG_OP(ReluGrad)
    .INPUT(gradients, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(features, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(backprops, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OP_END_FACTORY_REG(ReluGrad)

} // namespace ge

#endif // OP_PROTO_RELU_GRAD_PROTO_H_
