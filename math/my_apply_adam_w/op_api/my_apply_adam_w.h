/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use the file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file my_apply_adam_w.h
 * \brief MyApplyAdamW op_api header
 */

#ifndef ACLNN_MY_APPLY_ADAM_W_H
#define ACLNN_MY_APPLY_ADAM_W_H

#include "aclnn/aclnn_base.h"

namespace l0op {

/**
 * @brief MyApplyAdamW 算子接口
 * 
 * 实现 AdamW 优化器更新:
 *   m_new = beta1 * m + (1 - beta1) * grad
 *   v_new = beta2 * v + (1 - beta2) * grad^2
 *   var_new = var - lr * (m_new / (sqrt(v_new) + epsilon) + weight_decay * var)
 * 
 * @param var 模型参数（输入/输出，原地更新）
 * @param m 一阶矩估计（输入/输出，原地更新）
 * @param v 二阶矩估计（输入/输出，原地更新）
 * @param grad 梯度
 * @param lr 学习率
 * @param beta1 一阶矩衰减率（默认 0.9）
 * @param beta2 二阶矩衰减率（默认 0.999）
 * @param epsilon 数值稳定性常数（默认 1e-8）
 * @param weight_decay 权重衰减系数（默认 0.01）
 * @param executor 执行器
 * @return aclTensor* 更新后的 var
 */
const aclTensor* MyApplyAdamW(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* grad,
    float lr,
    float beta1,
    float beta2,
    float epsilon,
    float weight_decay,
    aclOpExecutor* executor);

} // namespace l0op

#endif // ACLNN_MY_APPLY_ADAM_W_H