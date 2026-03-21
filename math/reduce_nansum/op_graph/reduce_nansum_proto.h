/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
* 我们正常的版权申明，下面是我们的备注
*
* NOTE: Portions of this code were AI-generated and have been
* technically reviewed for functional accuracy and security
*/

/*!
 * \file reduce_nansum_proto.h
 * \brief
 */

#ifndef REDUCE_NANSUM_PROTO_H_
#define REDUCE_NANSUM_PROTO_H_
#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
* @brief Computes the sum of elements across dimensions of a tensor,
* treating Not a Numbers(NaNs) as zero .

* @par Inputs:
* Two inputs, including:
* @li x: A Tensor. Must be one of the following types of "T1":
*     float32, float16, bfloat16
* @li axis: A 1D list or tuple of "T2": int32 or int64. Specifies the dimensions to reduce . \n

* @par Attributes:
* keepdims: An optional bool. If "true", retains reduced dimensions with length 1. Defaults to "false" . \n

* @par Outputs:
* y: The reduced tensor. Has the same type and format as input "x" . \n

* @par Third-party framework compatibility
* Compatible with the Pytorch operator ReduceNansum.
*/
REG_OP(ReduceNansum)
    .INPUT(x, "T1")
    .INPUT(axes, "T2")
    .OUTPUT(y, "T1")
    .ATTR(keep_dims, Bool, false)
    .DATATYPE(T1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .DATATYPE(T2, TensorType::IndexNumberType())
    .OP_END_FACTORY_REG(ReduceNansum)

} // namespace ge

#endif