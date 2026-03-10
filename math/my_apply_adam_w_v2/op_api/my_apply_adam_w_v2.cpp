/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "my_apply_adam_w_v2.h"
#include "aclnn/opdev/make_op_executor.h"
#include "aclnn/opdev/op_def.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn/opdev/op_log.h"
#include "aclnn/opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MyApplyAdamWV2);

// AICORE算子kernel - 参数顺序与官方 apply_adam_w_v2 保持一致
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
    aclOpExecutor* executor)
{
    L0_DFX(
        MyApplyAdamWV2,
        var,
        m,
        v,
        max_grad_norm,
        grad,
        step,
        lr,
        beta1,
        beta2,
        weight_decay,
        epsilon,
        amsgrad,
        maximize);
    
    auto retAicore = ACL_SUCCESS;
    retAicore = ADD_TO_LAUNCHER_LIST_AICORE(
        MyApplyAdamWV2,
        OP_INPUT(var, m, v, grad, step, max_grad_norm),
        OP_ATTR(lr, beta1, beta2, weight_decay, epsilon, amsgrad, maximize));
    
    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamWV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
    }
    
    return;
}

} // namespace l0op
