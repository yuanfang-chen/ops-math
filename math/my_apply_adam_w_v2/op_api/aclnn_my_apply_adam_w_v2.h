/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_MY_APPLY_ADAM_W_V2_H_
#define OP_API_INC_MY_APPLY_ADAM_W_V2_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnMyApplyAdamWV2的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 *
 * 算子功能：实现 AdamW 优化器的参数更新
 * 
 * AdamW 是 Adam 优化器的改进版本，通过解耦权重衰减（decoupled weight decay）机制，
 * 提供更好的泛化性能。
 * 
 * 计算公式：
 * 梯度预处理：
 *   g_t = -g_t      if maximize = true
 *   g_t = g_t       if maximize = false
 * 
 * 动量更新：
 *   m_t = β₁ · m_{t-1} + (1 - β₁) · g_t
 *   v_t = β₂ · v_{t-1} + (1 - β₂) · g_t²
 * 
 * Beta Power 更新：
 *   β₁^t = β₁^{t-1} × β₁
 *   β₂^t = β₂^{t-1} × β₂
 * 
 * AMSGrad（可选）：
 *   v_t = max(v_t, max_grad_norm)  if amsgrad = true
 *   max_grad_norm = v_t
 * 
 * 偏差校正：
 *   m̂_t = m_t / (1 - β₁^t)
 *   v̂_t = v_t / (1 - β₂^t)
 * 
 * 参数更新（AdamW 核心）：
 *   θ_{t+1} = θ_t - η/(√v̂_t + ε) · m̂_t - η · λ · θ_t
 * 
 * @param [in|out] var: device侧的aclTensor，待更新的权重参数（θ），
 *                 数据类型支持float16/float32/bfloat16，shape支持1-8维ND格式。
 * @param [in|out] m: device侧的aclTensor，一阶动量（梯度的指数移动平均），
 *                 数据类型需要与var一致，shape需要与var一致。
 * @param [in|out] v: device侧的aclTensor，二阶动量（梯度平方的指数移动平均），
 *                 数据类型需要与var一致，shape需要与var一致。
 * @param [in] grad: device侧的aclTensor，梯度数据（g_t），
 *                 数据类型需要与var一致，shape需要与var一致。
 * @param [in|out] beta1_power: device侧的aclTensor，β₁^{t-1}，更新后返回β₁^t，
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in|out] beta2_power: device侧的aclTensor，β₂^{t-1}，更新后返回β₂^t，
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in] lr: device侧的aclTensor，学习率（η），
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in] weight_decay: device侧的aclTensor，权重衰减系数（λ），
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in] beta1: device侧的aclTensor，一阶动量衰减系数（通常0.9），
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in] beta2: device侧的aclTensor，二阶动量衰减系数（通常0.999），
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in] epsilon: device侧的aclTensor，数值稳定性常数（通常1e-8），
 *                 数据类型需要与var一致，shape必须为[1]。
 * @param [in|out] max_grad_norm: device侧的aclTensor，可选，AMSGrad使用，保存v的历史最大值，
 *                 数据类型需要与var一致，shape需要与var一致。amsgrad=true时必须提供。
 * @param [in] amsgrad: bool类型，是否使用AMSGrad变体，默认false。
 * @param [in] maximize: bool类型，是否最大化目标函数（梯度取反），默认false。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnMyApplyAdamWV2GetWorkspaceSize(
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
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnMyApplyAdamWV2的第二段接口，用于执行计算。
 *
 * 算子功能：实现 AdamW 优化器的参数更新
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnMyApplyAdamWV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_MY_APPLY_ADAM_W_V2_H_
