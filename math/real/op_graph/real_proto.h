/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR ANY KIND, EITHER EXPRESS OR IMPLIED,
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
 * @brief Returns the real part of a complex number.
 * If the input is already real, it will be returned unchanged.

 * @par Inputs:
 * input:A ND Tensor of type complex32, complex64, float16, float32.
 * - complex32: 2 * float16 (real, imag)
 * - complex64: 2 * float32 (real, imag)

 * @par Attributes:
 * Tout: An optional type attr, mean the output dtype for outputs. Defaults to DT_FLOAT(float32). \n

 * @par Outputs:
 * output:A ND Tensor of type float16, float32. Has the same shape as input.

 * @par Third-party framework compatibility.
 * Compatible with tensorflow Real operator.
 */
REG_OP(Real)
    .INPUT(input, "TSrc")
    .OUTPUT(output, "Tout")
    .ATTR(Tout, Int, DT_FLOAT)
    .DATATYPE(TSrc, TensorType({DT_COMPLEX32, DT_COMPLEX64, DT_FLOAT16, DT_FLOAT}))
    .DATATYPE(Tout, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(Real)
} // namespace ge
#endif
