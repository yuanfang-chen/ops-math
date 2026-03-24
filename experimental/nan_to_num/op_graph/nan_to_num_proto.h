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
 * \file nan_to_num_proto.h
 * \brief
*/
#ifndef EXPERIMENTAL_NAN_TO_NUM_PROTO_H_
#define EXPERIMENTAL_NAN_TO_NUM_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
* @brief Replace Nan, positive infinity, and negative infinity values in input
* with the values specified by nan, posinf, and neginf, respectively

* @par Inputs:
* x: A ND Tensor. Must be one of the following types: bfloat16, float16, float32. \n

* @par Attributes:
* @li nan: An required attribute of type float32,
        specifying the value to replace NaNs with.
* @li posinf: An required attribute of type float32,
        specifying the value to replace Infs with.
* @li neginf: An required attribute of type float32,
        specifying the value to replace -Infs with. \n

* @par Outputs:
* y: A ND Tensor of the same dtype as "x". \n

* @par Third-party framework compatibility
* Compatible with PyTorch operator nan_to_num.
*/
REG_OP(NanToNum)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .REQUIRED_ATTR(nan, Float)
    .REQUIRED_ATTR(posinf, Float)
    .REQUIRED_ATTR(neginf, Float)
    .OP_END_FACTORY_REG(NanToNum)

} // namespace ge

#endif // EXPERIMENTAL_NAN_TO_NUM_PROTO_H_