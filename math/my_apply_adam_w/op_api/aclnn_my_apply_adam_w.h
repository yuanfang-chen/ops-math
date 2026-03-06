/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_my_apply_adam_w.h
 * @brief ACLNN interface for my_apply_adam_w operator
 */

#ifndef OP_API_INC_ACLNN_MY_APPLY_ADAM_W_H_
#define OP_API_INC_ACLNN_MY_APPLY_ADAM_W_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMyApplyAdamWGetWorkspaceSize - First stage interface
 * @domain aclnn_math
 *
 * Operator function: Implements AdamW optimizer parameter update
 * Update formulas:
 *   m_t = β1 * m_{t-1} + (1 - β1) * g_t
 *   v_t = β2 * v_{t-1} + (1 - β2) * g_t^2
 *   m̂_t = m_t / (1 - β1^t)
 *   v̂_t = v_t / (1 - β2^t)
 *   θ_{t+1} = θ_t - η / (√v̂_t + ε) * m̂_t - η * λ * θ_t
 *
 * @param [in] var: Model parameters (input and output, in-place)
 * @param [in] m: First moment (input and output, in-place)
 * @param [in] v: Second moment (input and output, in-place)
 * @param [in] grad: Gradient
 * @param [in] lr: Learning rate (scalar tensor)
 * @param [in] beta1: First moment decay coefficient (scalar tensor)
 * @param [in] beta2: Second moment decay coefficient (scalar tensor)
 * @param [in] eps: Numerical stability term (scalar tensor)
 * @param [in] weight_decay: Weight decay coefficient (scalar tensor)
 * @param [in] beta1_power: beta1^t (scalar tensor)
 * @param [in] beta2_power: beta2^t (scalar tensor)
 * @param [out] workspaceSize: Required workspace size on device
 * @param [out] executor: Operator executor containing computation flow
 * @return aclnnStatus: Status code
 */
ACLNN_API aclnnStatus aclnnMyApplyAdamWGetWorkspaceSize(
    const aclTensor* var, const aclTensor* m, const aclTensor* v, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* eps, const aclTensor* weight_decay,
    const aclTensor* beta1_power, const aclTensor* beta2_power,
    uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnMyApplyAdamW - Second stage interface for execution
 *
 * @param [in] workspace: Workspace memory on device
 * @param [in] workspaceSize: Workspace size
 * @param [in] executor: Operator executor
 * @param [in] stream: ACL stream
 * @return aclnnStatus: Status code
 */
ACLNN_API aclnnStatus aclnnMyApplyAdamW(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_MY_APPLY_ADAM_W_H_
