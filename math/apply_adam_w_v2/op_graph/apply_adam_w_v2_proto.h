/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to License for details. You may not use this file except in compliance with License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in root of software repository for full text of the License.
 */

#ifndef APPLY_ADAM_W_V2_PROTO_H
#define APPLY_ADAM_W_V2_PROTO_H

namespace ge {
/**
 * @brief Apply AdamW optimizer with decoupled weight decay.
 *
 * @par Inputs:
 * @li var: An ND tensor. Support 1D ~ 8D. Must be one of following types:
 * float16, bfloat16, float32. This is a model parameter to be updated.
 * @li m: An ND tensor. Must have same shape and dtype as var. First moment tensor.
 * @li v: An ND tensor. Must have same shape and dtype as var. Second moment tensor.
 * @li grad: An ND tensor. Must have same shape and dtype as var. Gradient tensor.
 * @li lr: A scalar tensor with shape [1]. Must have same dtype as var. Learning rate.
 * @li beta1: A scalar tensor with shape [1]. Must have same dtype as var. Exponential decay rate for first moment.
 * @li beta2: A scalar tensor with shape [1]. Must have same dtype as var. Exponential decay rate for second moment.
 * @li eps: A scalar tensor with shape [1]. Must have same dtype as var. Small constant for numerical stability.
 * @li weight_decay: A scalar tensor with shape [1]. Must have same dtype as var. Weight decay coefficient.
 * @li beta1_power: A scalar tensor with shape [1]. Must have same dtype as var. beta1 raised to power t.
 * @li beta2_power: A scalar tensor with shape [1]. Must have same dtype as var. beta2 raised to power t.
 *
 * @par Outputs:
 * @li var: Updated model parameter (in-place update).
 * @li m: Updated first moment tensor (in-place update).
 * @li v: Updated second moment tensor (in-place update).
 *
 * @par Third-party framework compatibility.
 * Compatible with PyTorch AdamW optimizer.
 */
REG_OP(ApplyAdamWV2)
    .INPUT(var, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(m, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(v, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(grad, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(lr, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(beta1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(beta2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(eps, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(weight_decay, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(beta1_power, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(beta2_power, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(m, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(v, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OP_END_FACTORY_REG(ApplyAdamWV2)
} // namespace ge

#endif // APPLY_ADAM_W_V2_PROTO_H
