/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file stateless_random_choice_with_mask_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_STATELESS_RANDOM_CHOICE_WITH_MASK_OPS_H_
#define OPS_OP_PROTO_INC_STATELESS_RANDOM_CHOICE_WITH_MASK_OPS_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
* @brief Generate stateless random choice for tensor input . \n

* @par Inputs:
include:
* @li x: 1-D. The shape of the input tensor. A tensor of type bool.
* @li count: A tensor of type int32.
* must be greater than or equal to 0.
* @li seed: If seed is set to be -1, and offset is set to be 0, the random number
* generator is seeded by a random seed. Otherwise, it is seeded by the given seed.
* A tensor of type int64.
* @li offset: To avoid seed collision. A tensor of type int64.

* @par Outputs:
* y: A tensor. The tensor of type support int32.
* mask: A tensor. The tensor of type support bool.
*/

REG_OP(StatelessRandomChoiceWithMask)
    .INPUT(x, TensorType({DT_BOOL}))
    .INPUT(count, TensorType({DT_INT32}))
    .INPUT(seed, TensorType({DT_INT64}))
    .INPUT(offset, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_INT32}))
    .OUTPUT(mask, TensorType({DT_BOOL}))
    .OP_END_FACTORY_REG(StatelessRandomChoiceWithMask)
}  // namespace ge

#endif  // OPS_OP_PROTO_INC_STATELESS_RANDOM_CHOICE_WITH_MASK_OPS_H_
