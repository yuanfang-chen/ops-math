/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file mirror_pad_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_MIRROR_PAD_OPS_H_
#define OPS_OP_PROTO_INC_MIRROR_PAD_OPS_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Performs mirror (reflection) padding on the input tensor according to the specified padding sizes.
*
* Mirror padding (also known as reflection padding) fills the edges of the input tensor by reflecting 
* the values from the tensor's boundary along each dimension, as specified by the `paddings` tensor. 
* Unlike constant padding, the filled values are derived from the input tensor itself in a mirrored manner.
*
*@par Inputs:
* Two inputs, including:
*@li x: A Tensor. The input tensor to be padded. 
* Type must be one of the following types: float16 (DT_FLOAT16), float32 (DT_FLOAT), bfloat16 (DT_BF16).
*@li paddings: A Tensor. Specifies the padding size for each dimension of the input tensor. 
* The shape of `paddings` must be [num_dims, 2], where `num_dims` is the rank of input `x`. 
* Each row [pad_left, pad_right] indicates the number of elements to pad on the left (before) and right (after) 
* the corresponding dimension of `x`. Type must be one of the following types: float16 (DT_FLOAT16), float32 (DT_FLOAT), bfloat16 (DT_BF16). \n
*
*@par Outputs:
*y: A Tensor. The padded output tensor with the same data type as input `x`. 
* The shape of `y` is determined by the input shape plus the padding sizes: 
* for each dimension i, output_shape[i] = input_shape[i] + paddings[i][0] + paddings[i][1]. \n
*
*@par Third-party framework compatibility
* Compatible with PyTorch operator `torch.nn.functional.pad` (mode='reflect') / `torch.nn.ReflectionPad*`, 
* and TensorFlow operator `tf.pad` (mode='REFLECT') / `tf.raw_ops.MirrorPad`.
*/
REG_OP(MirrorPad)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(paddings, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OP_END_FACTORY_REG(MirrorPad)

} // namespace ge

#endif // OPS_OP_PROTO_INC_MIRROR_PAD_OPS_H_