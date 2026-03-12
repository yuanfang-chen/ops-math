/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_OP_MY_APPLY_ADAM_W_V2_H_
#define OP_API_INC_LEVEL0_OP_MY_APPLY_ADAM_W_V2_H_

#include "aclnn/opdev/op_executor.h"

namespace l0op {
/**
 * @brief L0层MyApplyAdamWV2算子接口
 * 参数顺序与官方 apply_adam_w_v2 保持一致
 */
void MyApplyAdamWV2(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    aclTensor* max_grad_norm,
    const aclTensor* grad,
    const aclTensor* step,
    float lr,
    float beta1,
    float beta2,
    float weight_decay,
    float epsilon,
    bool amsgrad,
    bool maximize,
    aclOpExecutor* executor);
}

#endif // OP_API_INC_LEVEL0_OP_MY_APPLY_ADAM_W_V2_H_
