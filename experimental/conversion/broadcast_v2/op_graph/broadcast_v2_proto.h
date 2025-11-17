/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua<@LePenseur>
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

/* !
 * \file broadcast_v2_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_BROADCAST_V2_H_
#define OPS_OP_PROTO_INC_BROADCAST_V2_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Broadcast an input tensor to a target shape.
*@par Inputs:
*One input:
* @li x: The input tensor to be broadcast. Supported types: float32, float16.
*@par Outputs:
* @li y: The output tensor after broadcasting. Same type and layout as the input.
*@par Description:
*Broadcasts the input tensor x to the required shape following standard broadcasting semantics.
*The target shape is provided by the surrounding graph (as an attribute or auxiliary input depending on runtime).
*@par Third-party framework compatibility
*Compatible with TensorFlow BroadcastV2 / BroadcastTo.
*/
REG_OP(BroadcastV2)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OP_END_FACTORY_REG(BroadcastV2)

} // namespace ge

#endif // OPS_OP_PROTO_INC_BROADCAST_V2_H_