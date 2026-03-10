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
 * \file tile_proto.h
 * \brief
 */

#ifndef OP_PROTO_TILE_PROTO_H_
#define OP_PROTO_TILE_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
 * @brief Repeats a tensor along each dimension by the given multiples.
 *
 * @par Inputs:
 * @li x: A tensor of type float16, float32, bfloat16, int32, int16, int8, uint8, uint16, uint32, uint64, bool, complex64.
 * @li multiples: A 1-D tensor of type int32, specifying the repeat count for each dimension.
 *
 * @par Outputs:
 * @li y: A tensor with the same type as x. y.shape[i] = x.shape[i] * multiples[i].
 *
 * @par Third-party framework compatibility
 * Compatible with the PyTorch operator tensor.repeat().
 */

REG_OP(Tile)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16,
                          DT_INT32, DT_INT16, DT_INT8,
                          DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64,
                          DT_BOOL, DT_COMPLEX64}))
    .INPUT(multiples, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16,
                           DT_INT32, DT_INT16, DT_INT8,
                           DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64,
                           DT_BOOL, DT_COMPLEX64}))
    .OP_END_FACTORY_REG(Tile);

} // namespace ge

#endif // OP_PROTO_TILE_PROTO_H_
