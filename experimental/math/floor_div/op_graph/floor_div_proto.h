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
 * \file floor_div_proto.h
 * \brief
*/
#ifndef OPS_OP_PROTO_INC_FLOOR_DIV_H_
#define OPS_OP_PROTO_INC_FLOOR_DIV_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns floor(x1/x2).
*@par Inputs:
*Two inputs, including:
* @li x1: A ND Tensor. Must be one of the following types: float32, half, int32, int8, uint8, bfloat16.
* @li x2: A ND Tensor. Must be one of the following types: float32, half, int32, int8, uint8, bfloat16. \n

*@par Outputs:
*y: A ND Tensor. Must be one of the following types: float32, half, int32, int8, uint8, bfloat16.
*@par Third-party framework compatibility
*Compatible with the TensorFlow operator FloorDiv.
*/
REG_OP(FloorDiv)
    .INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT8, DT_UINT8, DT_BF16}))
    .INPUT(x2, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT8, DT_UINT8, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_INT8, DT_UINT8, DT_BF16}))
    .OP_END_FACTORY_REG(FloorDiv)

} // namespace ge

#endif // OPS_OP_PROTO_INC_FloorDiv_H_