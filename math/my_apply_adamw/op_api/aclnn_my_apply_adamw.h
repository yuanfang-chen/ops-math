/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_MY_APPLY_ADAMW_H_
#define OP_API_INC_LEVEL2_ACLNN_MY_APPLY_ADAMW_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ACLNN_MAX_SHAPE_RANK 8

/**
 * @brief aclnnMyApplyAdamw的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_math
 * 算子功能：AdamW优化器，原地更新参数
 * 计算公式：
 * exp_avg = beta1 * exp_avg + (1 - beta1) * grad
 * exp_avg_sq = beta2 * exp_avg_sq + (1 - beta2) * grad^2
 * bias_correction1 = 1 - beta1^step
 * bias_correction2 = 1 - beta2^step
 * step_size = learning_rate / bias_correction1
 * var = var - step_size * (exp_avg / bias_correction1) / (sqrt(exp_avg_sq / bias_correction2) + epsilon)
 *       - learning_rate * weight_decay * var
 *
 * @param [in] var: 参数张量（待更新）。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16(仅昇腾910B AI处理器、昇腾910_93 AI处理器、昇腾950 AI处理器支持),
 * 数据格式支持ND，支持非连续的Tensor。
 * @param [in] grad: 梯度张量。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND，支持非连续的Tensor。
 * @param [in] expAvg: 一阶动量张量。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND，支持非连续的Tensor。
 * @param [in] expAvgSq: 二阶动量张量。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND，支持非连续的Tensor。
 * @param [in] learningRate: 学习率，double类型标量。
 * @param [in] beta1: 一阶动量衰减系数，double类型标量，范围[0, 1)。
 * @param [in] beta2: 二阶动量衰减系数，double类型标量，范围[0, 1)。
 * @param [in] epsilon: 数值稳定性项，double类型标量，必须大于0。
 * @param [in] weightDecay: 权重衰减系数，double类型标量，必须大于等于0。
 * @param [in] step: 训练步数，int64_t类型标量，必须大于等于1。
 * @param [out] varOut: 更新后的参数张量。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND，支持非连续的Tensor。
 * @param [out] expAvgOut: 更新后的一阶动量张量。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND，支持非连续的Tensor。
 * @param [out] expAvgSqOut: 更新后的二阶动量张量。npu device侧的aclTensor,
 * 数据类型支持FLOAT、FLOAT16、BFLOAT16，数据格式支持ND，支持非连续的Tensor。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包括算子计算流程
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMyApplyAdamwGetWorkspaceSize(
    const aclTensor* var,
    const aclTensor* grad,
    const aclTensor* expAvg,
    const aclTensor* expAvgSq,
    double learningRate,
    double beta1,
    double beta2,
    double epsilon,
    double weightDecay,
    int64_t step,
    aclTensor* varOut,
    aclTensor* expAvgOut,
    aclTensor* expAvgSqOut,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

/**
 * @brief aclnnMyApplyAdamw的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口aclnnMyApplyAdamwGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnMyApplyAdamw(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_MY_APPLY_ADAMW_H_