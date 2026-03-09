/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "my_apply_adam_w_v2.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MyApplyAdamWV2);

// AICORE算子kernel
void MyApplyAdamWV2(
    aclTensor* var,
    aclTensor* m,
    aclTensor* v,
    const aclTensor* grad,
    aclTensor* beta1_power,
    aclTensor* beta2_power,
    const aclTensor* lr,
    const aclTensor* weight_decay,
    const aclTensor* beta1,
    const aclTensor* beta2,
    const aclTensor* epsilon,
    aclTensor* max_grad_norm,
    bool amsgrad,
    bool maximize,
    aclOpExecutor* executor)
{
    L0_DFX(
        MyApplyAdamWV2,
        var,
        m,
        v,
        grad,
        beta1_power,
        beta2_power,
        lr,
        weight_decay,
        beta1,
        beta2,
        epsilon,
        max_grad_norm,
        amsgrad,
        maximize);
    
    auto retAicore = ACL_SUCCESS;
    // 使用框架宏ADD_TO_LAUNCHER_LIST_AICORE，将MyApplyAdamWV2算子加入任务队列
    // MyApplyAdamWV2是算子的OpType，var/m/v等是算子的输入，无输出（inplace更新）
    retAicore = ADD_TO_LAUNCHER_LIST_AICORE(
        MyApplyAdamWV2,
        OP_INPUT(var, m, v, grad, beta1_power, beta2_power, lr, weight_decay, beta1, beta2, epsilon, max_grad_norm),
        OP_ATTR(amsgrad, maximize));
    
    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MyApplyAdamWV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
    }
    
    return;
}

} // namespace l0op
