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
 * \file real_div_proto.h
 * \brief
*/

#ifndef OP_PROTO_REALDIV_PROTO_H_
#define OP_PROTO_REALDIV_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"
namespace ge {
/**
* @brief Computes the realdiv.

*@par Inputs:
* @li x1: A tensor of type float16, float32, bf16, bool, int32.
* @li x2: A tensor of type float16, float32, bf16, bool, int32.
*@par Outputs:
* y: A tensor of type float16, float32, bf16, bool, int32.

*@par Third-party framework compatibility
* Compatible with the Tensorflow operator RealDiv.
*/

REG_OP(RealDiv)
    .INPUT(x1, TensorType({DT_BF16, DT_FLOAT, DT_FLOAT16, DT_BOOL, DT_INT32}))
    .INPUT(x2, TensorType({DT_BF16, DT_FLOAT, DT_FLOAT16, DT_BOOL, DT_INT32}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT, DT_FLOAT16, DT_FLOAT, DT_INT32}))
    .OP_END_FACTORY_REG(RealDiv);

} // namespace ge

#endif // OP_PROTO_REALDIV_PROTO_H_